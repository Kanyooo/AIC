import copy

try:
    import waitGPU

    waitGPU.wait(utilization=50, memory_ratio=0.5, available_memory=5000, interval=9, nproc=1, ngpu=1)
except ImportError:
    pass

import torch
import torch.nn as nn
import torch.optim as optim

torch.set_default_dtype(torch.float64)

import operator
from functools import reduce
from torch.utils.data import TensorDataset, DataLoader

import numpy as np
import pickle
import time
from setproctitle import setproctitle
import os
import argparse

from utils import my_hash, str_to_bool
import default_args

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(description='prime_dual')
    parser.add_argument('--probType', type=str, default='simple',
                        choices=['simple', 'nonconvex', 'acopf57'], help='problem type')
    parser.add_argument('--simpleVar', type=int,
                        help='number of decision vars for simple problem')
    parser.add_argument('--simpleIneq', type=int,
                        help='number of inequality constraints for simple problem')
    parser.add_argument('--simpleEq', type=int,
                        help='number of equality constraints for simple problem')
    parser.add_argument('--simpleEx', type=int,
                        help='total number of datapoints for simple problem')
    parser.add_argument('--nonconvexVar', type=int,
                        help='number of decision vars for nonconvex problem')
    parser.add_argument('--nonconvexIneq', type=int,
                        help='number of inequality constraints for nonconvex problem')
    parser.add_argument('--nonconvexEq', type=int,
                        help='number of equality constraints for nonconvex problem')
    parser.add_argument('--nonconvexEx', type=int,
                        help='total number of datapoints for nonconvex problem')
    parser.add_argument('--epochs', type=int, default=500,
                        help='number of neural network epochs')
    parser.add_argument('--outEpochs', type=int, default=5,
                        help='number of neural network epochs')
    parser.add_argument('--batchSize', type=int,
                        help='training batch size')
    parser.add_argument('--lr', type=float,
                        help='neural network learning rate')
    parser.add_argument('--hiddenSize', type=int, default=500,
                        help='hidden layer size for neural network')
    parser.add_argument('--softWeight', type=float, default=50,
                        help='total weight given to constraint violations in loss')
    parser.add_argument('--softWeightEqFrac', type=float,
                        help='fraction of weight given to equality constraints (vs. inequality constraints) in loss')
    parser.add_argument('--useCompl', type=str_to_bool, default=False,
                        help='whether to use completion')
    parser.add_argument('--useTrainCorr', type=str_to_bool,
                        help='whether to use correction during training')
    parser.add_argument('--useTestCorr', type=str_to_bool,
                        help='whether to use correction during testing')
    parser.add_argument('--corrMode', choices=['partial', 'full'], default='full',
                        help='employ DC3 correction (partial) or naive correction (full)')
    parser.add_argument('--corrTrainSteps', type=int,
                        help='number of correction steps during training')
    parser.add_argument('--corrTestMaxSteps', type=int,
                        help='max number of correction steps during testing')
    parser.add_argument('--corrEps', type=float,
                        help='correction procedure tolerance')
    parser.add_argument('--corrLr', type=float,
                        help='learning rate for correction procedure')
    parser.add_argument('--corrMomentum', type=float,
                        help='momentum for correction procedure')
    parser.add_argument('--saveAllStats', type=str_to_bool,
                        help='whether to save all stats, or just those from latest epoch')
    parser.add_argument('--resultsSaveFreq', type=int,
                        help='how frequently (in terms of number of epochs) to save stats to file')

    args = parser.parse_args()
    args = vars(args)  # change to dictionary
    defaults = default_args.method_default_args(args['probType'])
    for key in defaults.keys():
        if args[key] is None:
            args[key] = defaults[key]
    print(args)

    setproctitle('prime_dual-{}'.format(args['probType']))

    # Load data, and put on GPU if needed
    prob_type = args['probType']
    if prob_type == 'simple':
        filepath = os.path.join('datasets', 'simple', "random_simple_dataset_var{}_ineq{}_eq{}_ex{}".format(
            args['simpleVar'], args['simpleIneq'], args['simpleEq'], args['simpleEx']))
    elif prob_type == 'nonconvex':
        filepath = os.path.join('datasets', 'nonconvex', "random_nonconvex_dataset_var{}_ineq{}_eq{}_ex{}".format(
            args['nonconvexVar'], args['nonconvexIneq'], args['nonconvexEq'], args['nonconvexEx']))
    elif prob_type == 'acopf57':
        filepath = os.path.join('datasets', 'acopf', 'acopf57_dataset')
    else:
        raise NotImplementedError

    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    for attr in dir(data):
        var = getattr(data, attr)
        if not callable(var) and not attr.startswith("__") and torch.is_tensor(var):
            try:
                setattr(data, attr, var.to(DEVICE))
            except AttributeError:
                pass
    data._device = DEVICE

    dirStr = 'useCompl_' + str(args['useCompl']) + '_batchSize_' + str(args['batchSize']) + '_inner_epoch_' + str(args['epochs']) \
             + '_softWeight_' + str(args['softWeight']) + '_out_epoch_' + str(args['outEpochs'])

    save_dir = os.path.join('results', str(data), 'PDLmethod', dirStr,
                            str(time.strftime('%Y_%m_%d %H_%M_%S', time.localtime(time.time()))))

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    with open(os.path.join(save_dir, 'args.dict'), 'wb') as f:
        pickle.dump(args, f)

    # Run method
    train_net(data, args, save_dir)

def update_rho(rho, rho_max, alpha, tau, v_k, v_prev):
    if v_k > tau * v_prev:
        rho = min(rho * alpha, rho_max)  # 更新 rho 但不超过 rho_max
    return rho


def compute_violation(data, X, Y, mu_k, rho):
    ineq_dist = data.ineq_dist(X, Y)
    eq_res = torch.abs(data.eq_resid(X, Y))
    # 计算不等式约束违反值
    sigma_x = torch.max(torch.norm(ineq_dist, p=float('inf')), torch.norm(-mu_k / rho, p=float('inf')))
    # 返回最大违反值
    return torch.max(torch.max(torch.abs(eq_res), torch.abs(sigma_x)))


def train_net(data, args, save_dir):
    solver_step = args['lr']
    nepochs = args['epochs']
    batch_size = args['batchSize']

    train_dataset = TensorDataset(data.trainX)
    valid_dataset = TensorDataset(data.validX)
    test_dataset = TensorDataset(data.testX)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=len(valid_dataset))
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset))

    primal_net = PrimalNetwork(data, args)
    primal_net.to(DEVICE)
    primal_opt = optim.Adam(primal_net.parameters(), lr=1e-4)

    dual_net = DualNetwork(data, args)
    dual_net.to(DEVICE)
    dual_opt = optim.Adam(dual_net.parameters(), lr=1e-4)

    stats = {}
    rho_max = 5000  # 惩罚系数的最大值
    rho = 1 # 初始惩罚系数
    alpha = 10  # 惩罚系数增加的因子
    tau = 0.5  # 容忍度
    v_k = float('inf')  # 当前迭代的最大违反值
    for i in range(7):
        v_prev = v_k
        for l in range(500):
            epoch_stats = {}
            # Get valid loss
            primal_net.eval()
            dual_net.eval()
            for Xvalid in valid_loader:
                Xvalid = Xvalid[0].to(DEVICE)
                eval_net(data, Xvalid, primal_net, dual_net, rho, args, 'valid', epoch_stats)

            # Get test loss
            primal_net.eval()
            dual_net.eval()
            for Xtest in test_loader:
                Xtest = Xtest[0].to(DEVICE)
                eval_net(data, Xtest, primal_net, dual_net, rho, args, 'test', epoch_stats)

            primal_net.train()
            dual_net.eval()
            for Xtrain in train_loader:
                Xtrain = Xtrain[0].to(DEVICE)
                start_time = time.time()
                primal_opt.zero_grad()
                Yhat_train = primal_net(Xtrain)
                mu, lambda_ = dual_net(Xtrain)
                train_prime_loss = primal_loss(data, Xtrain, Yhat_train, mu, lambda_, rho, args)
                train_prime_loss.sum().backward()
                primal_opt.step()
                train_time = time.time() - start_time
                dict_agg(epoch_stats, 'train_prime_loss', train_prime_loss.detach().cpu().numpy())
                dict_agg(epoch_stats, 'train_prime_time', train_time, op='sum')
            print(
                'Epoch {}: train prime loss {:.4f}, eval {:.4f}, ineq max {:.4f}, ineq mean {:.4f}, eq max {:.4f}, eq mean {:.4f}, time {:.4f}'.format(
                    l, np.mean(epoch_stats['train_prime_loss']), np.mean(epoch_stats['valid_eval']),
                    np.mean(epoch_stats['valid_ineq_max']), np.mean(epoch_stats['valid_ineq_mean']),
                    np.mean(epoch_stats['valid_eq_max']), np.mean(epoch_stats['valid_eq_mean']),
                    np.mean(epoch_stats['valid_time'])))

        primal_net.eval()
        dual_net.eval()
        for Xtrain in train_loader:
            Xtrain = Xtrain[0].to(DEVICE)
            Yhat_train = primal_net(Xtrain)
            mu_k, lambda_k = dual_net(Xtrain)
            # 计算当前样本的违反值
            violation = compute_violation(data, Xtrain, Yhat_train, lambda_k, rho)
            # 更新最大违反值
            v_k = max(v_k, violation.item())

        dual_net_k = copy.deepcopy(dual_net)
        primal_net.eval()
        dual_net_k.eval()
        dual_net.train()
        for l in range(nepochs):
            for Xtrain in train_loader:
                Xtrain = Xtrain[0].to(DEVICE)
                start_time = time.time()
                dual_opt.zero_grad()
                mu, lambda_ = dual_net(Xtrain)
                mu_k, lambda_k = dual_net_k(Xtrain)
                Yhat_train = primal_net(Xtrain)
                train_dual_loss = dual_loss(data, Xtrain, Yhat_train, mu_k, lambda_k, mu, lambda_, rho)
                train_dual_loss.sum().backward()
                dual_opt.step()
                train_time = time.time() - start_time
                dict_agg(epoch_stats, 'train_dual_loss', train_dual_loss.detach().cpu().numpy())
                dict_agg(epoch_stats, 'train_dual_time', train_time, op='sum')
            if l % 10 == 0:
                print(
                    'inner dual Epoch {}: train dual loss {:.4f}'.format(
                        l, np.mean(epoch_stats['train_dual_loss'])))
        if i > 1:
            rho = update_rho(rho, rho_max, alpha, tau, v_k, v_prev)



        if args['saveAllStats']:
            if i == 0:
                for key in epoch_stats.keys():
                    stats[key] = np.expand_dims(np.array(epoch_stats[key]), axis=0)
            else:
                for key in epoch_stats.keys():
                    stats[key] = np.concatenate((stats[key], np.expand_dims(np.array(epoch_stats[key]), axis=0)))
        else:
            stats = epoch_stats

        if (i % args['resultsSaveFreq'] == 0):
            with open(os.path.join(save_dir, 'stats.dict'), 'wb') as f:
                pickle.dump(stats, f)
            with open(os.path.join(save_dir, 'solver_net.dict'), 'wb') as f:
                torch.save(primal_net.state_dict(), f)

    with open(os.path.join(save_dir, 'stats.dict'), 'wb') as f:
        pickle.dump(stats, f)
    with open(os.path.join(save_dir, 'primal_net.dict'), 'wb') as f:
        torch.save(primal_net.state_dict(), f)
    return primal_net, stats


# Modifies stats in place
def dict_agg(stats, key, value, op='concat'):
    if key in stats.keys():
        if op == 'sum':
            stats[key] += value
        elif op == 'concat':
            stats[key] = np.concatenate((stats[key], value), axis=0)
        else:
            raise NotImplementedError
    else:
        stats[key] = value


# Modifies stats in place
def eval_net(data, X, primal_net, dual_net, rho, args, prefix, stats):
    eps_converge = args['corrEps']
    make_prefix = lambda x: "{}_{}".format(prefix, x)

    start_time = time.time()
    Y = primal_net(X)

    mu_k, lambda_k = dual_net(X)
    base_end_time = time.time()

    Ycorr = Y
    end_time = time.time()

    Ynew = Y
    raw_end_time = time.time()

    dict_agg(stats, make_prefix('time'), end_time - start_time, op='sum')
    dict_agg(stats, make_prefix('loss'), primal_loss(data, X, Ynew, mu_k, lambda_k, rho, args).detach().cpu().numpy())
    dict_agg(stats, make_prefix('eval'), data.obj_fn(Ycorr).detach().cpu().numpy())
    dict_agg(stats, make_prefix('dist'), torch.norm(Ycorr - Y, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_max'), torch.max(data.ineq_dist(X, Ycorr), dim=1)[0].detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_mean'), torch.mean(data.ineq_dist(X, Ycorr), dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_num_viol_0'),
             torch.sum(data.ineq_dist(X, Ycorr) > eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_num_viol_1'),
             torch.sum(data.ineq_dist(X, Ycorr) > 10 * eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('ineq_num_viol_2'),
             torch.sum(data.ineq_dist(X, Ycorr) > 100 * eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_max'),
             torch.max(torch.abs(data.eq_resid(X, Ycorr)), dim=1)[0].detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_mean'),
             torch.mean(torch.abs(data.eq_resid(X, Ycorr)), dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_num_viol_0'),
             torch.sum(torch.abs(data.eq_resid(X, Ycorr)) > eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_num_viol_1'),
             torch.sum(torch.abs(data.eq_resid(X, Ycorr)) > 10 * eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('eq_num_viol_2'),
             torch.sum(torch.abs(data.eq_resid(X, Ycorr)) > 100 * eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('raw_time'), (raw_end_time - end_time) + (base_end_time - start_time), op='sum')
    dict_agg(stats, make_prefix('raw_eval'), data.obj_fn(Ynew).detach().cpu().numpy())
    dict_agg(stats, make_prefix('raw_ineq_max'), torch.max(data.ineq_dist(X, Ynew), dim=1)[0].detach().cpu().numpy())
    dict_agg(stats, make_prefix('raw_ineq_mean'), torch.mean(data.ineq_dist(X, Ynew), dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('raw_ineq_num_viol_0'),
             torch.sum(data.ineq_dist(X, Ynew) > eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('raw_ineq_num_viol_1'),
             torch.sum(data.ineq_dist(X, Ynew) > 10 * eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('raw_ineq_num_viol_2'),
             torch.sum(data.ineq_dist(X, Ynew) > 100 * eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('raw_eq_max'),
             torch.max(torch.abs(data.eq_resid(X, Ynew)), dim=1)[0].detach().cpu().numpy())
    dict_agg(stats, make_prefix('raw_eq_mean'),
             torch.mean(torch.abs(data.eq_resid(X, Ynew)), dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('raw_eq_num_viol_0'),
             torch.sum(torch.abs(data.eq_resid(X, Ynew)) > eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('raw_eq_num_viol_1'),
             torch.sum(torch.abs(data.eq_resid(X, Ynew)) > 10 * eps_converge, dim=1).detach().cpu().numpy())
    dict_agg(stats, make_prefix('raw_eq_num_viol_2'),
             torch.sum(torch.abs(data.eq_resid(X, Ynew)) > 100 * eps_converge, dim=1).detach().cpu().numpy())
    return stats


def primal_loss(data, X, Y, mu, lambda_, rho, args):
    obj_cost = data.obj_fn(Y)
    ineq_dist = data.ineq_dist(X, Y)
    eq_res = torch.abs(data.eq_resid(X, Y))
    ineq_penalty = torch.sum(nu(ineq_dist, True), dim=1)
    eq_penalty = torch.sum(nu(eq_res, False), dim=1)
    eq_cost = torch.sum(lambda_ * eq_res, dim=1)
    ineq_cost = torch.sum(mu * ineq_dist, dim=1)
    return obj_cost + args['softWeight'] * (ineq_cost + eq_cost + (rho / 2) * (ineq_penalty + eq_penalty))


def nu(constraints, is_inequality):
    if is_inequality:
        # 不等式约束的惩罚项
        return torch.clamp(constraints, min=0) ** 2
    else:
        # 等式约束的惩罚项
        return constraints ** 2

def dual_loss(data, X, Y, mu_k, lambda_k, mu, lambda_, rho):
    ineq_dist = data.ineq_dist(X, Y)
    eq_res = torch.abs(data.eq_resid(X, Y))
    mu_target = torch.max(mu_k + rho * ineq_dist, torch.zeros_like(mu_k))
    lambda_target = lambda_k + rho * eq_res
    loss_mu = torch.norm(mu - mu_target, dim=1, p=1)
    loss_lambda = torch.norm(lambda_ - lambda_target, dim=1, p=1)
    return loss_mu + loss_lambda

######### Models
class DualNetwork(nn.Module):
    def __init__(self, data, args):
        super(DualNetwork, self).__init__()
        self.fc1 = nn.Linear(data.xdim, 500)
        self.fc2 = nn.Linear(data.xdim, 500)
        out_feature_mu = 142
        out_feature_lambda = 142
        if args['probType'] == 'acopf57':
            out_feature_mu = 142
            out_feature_lambda = 114
        elif args['probType'] == 'simple':
            out_feature_mu = 50
            out_feature_lambda = 50
        elif args['probType'] == 'nonconvex':
            out_feature_mu = 50
            out_feature_lambda = 50
        self.fc_mu = nn.Linear(500, out_feature_mu)
        self.fc_lambda = nn.Linear(500, out_feature_lambda)

    def forward(self, x):
        mu = nn.ReLU()(self.fc1(x))
        lambda_ = nn.ReLU()(self.fc2(x))
        mu = nn.ReLU()(self.fc_mu(mu))
        lambda_ = nn.ReLU()(self.fc_lambda(lambda_))
        return mu, lambda_

class PrimalNetwork(nn.Module):
    def __init__(self, data, args):
        super().__init__()
        self._data = data
        self._args = args
        layer_sizes = [data.xdim, self._args['hiddenSize'], self._args['hiddenSize']]
        layers = reduce(operator.add,
                        [[nn.Linear(a, b), nn.ReLU()]
                         for a, b in zip(layer_sizes[0:-1], layer_sizes[1:])])

        output_dim = data.ydim - data.nknowns

        if self._args['useCompl']:
            layers += [nn.Linear(layer_sizes[-1], output_dim - data.neq)]
        else:
            layers += [nn.Linear(layer_sizes[-1], output_dim)]

        for layer in layers:
            if type(layer) == nn.Linear:
                nn.init.kaiming_normal_(layer.weight)

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        out = self.net(x)

        if self._args['useCompl']:
            if 'acopf' in self._args['probType']:
                out = nn.Sigmoid()(out)  # used to interpolate between max and min values
            return self._data.complete_partial(x, out)
        else:
            if 'acopf' in self._args['probType']:
                out = nn.Sigmoid()(out)  # used to interpolate between max and min values
            return self._data.process_output(x, out)

if __name__ == '__main__':
    main()
