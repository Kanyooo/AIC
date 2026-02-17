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
    parser = argparse.ArgumentParser(description='DC3')
    parser.add_argument('--probType', type=str, default='acopf118',
                        choices=['simple', 'nonconvex', 'acopf57', 'acopf118'], help='problem type')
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
    parser.add_argument('--epochs', type=int,
                        help='number of neural network epochs')
    parser.add_argument('--batchSize', type=int,
                        help='training batch size')
    parser.add_argument('--lr', type=float,
                        help='neural network learning rate')
    parser.add_argument('--hiddenSize', type=int, default=500,
                        help='hidden layer size for neural network')
    parser.add_argument('--kEpochs', type=int,
                        help='the number of outer iterations')
    parser.add_argument('--rhoMax', type=int,
                        help='max rho')
    parser.add_argument('--alpha', type=int, default=10,
                        help='update rho')
    parser.add_argument('--softWeight', type=float, default=30,
                        help='total weight given to constraint violations in loss')
    parser.add_argument('--softWeightEqFrac', type=float,
                        help='fraction of weight given to equality constraints (vs. inequality constraints) in loss')
    parser.add_argument('--useCompl', type=str_to_bool,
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
    parser.add_argument('--corrLr', type=float, default=1e-4,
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

    setproctitle('DC3-{}'.format(args['probType']))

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
    elif prob_type == 'acopf118':
        filepath = os.path.join('datasets', 'acopf', 'acopf118_dataset')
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

    dirStr = 'useCompl_' + str(args['useCompl']) + '_batchSize_' + str(args['batchSize'])
    save_dir = os.path.join('results', str(data), 'ALMmethod_with_grad_cvx', dirStr,
                            str(time.strftime('%Y_%m_%d %H_%M_%S', time.localtime(time.time()))))
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    with open(os.path.join(save_dir, 'args.dict'), 'wb') as f:
        pickle.dump(args, f)

    start_time = time.time()
    # Run method
    train_net(data, args, save_dir)
    print('time cost : %.5f sec' % (time.time() - start_time))

def compute_violation(data, X, Y, mu_k, rho):
    ineq_res = data.ineq_dist(X, Y)
    eq_res = data.eq_resid(X, Y)
    sigma_x = torch.max(ineq_res, -mu_k / rho)
    return torch.max(torch.norm(eq_res, p=float('inf')), torch.norm(sigma_x, p=float('inf')))

def update_rho(rho, rho_max, alpha, tau, v_k, v_prev, args):
    if v_k > tau * v_prev:
        rho = min(rho * alpha, rho_max)  # 更新 rho 但不超过 rho_max

    return rho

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

    solver_net = NNSolver(data, args)
    constraints = weightConstraint()
    solver_net.to(DEVICE)
    solver_opt = optim.Adam(solver_net.parameters(), lr=solver_step)

    stats = {}
    rho_max, rho, alpha, tau, v_k = args['rhoMax'], 1, args['alpha'], 0.8, float('-inf')
    lambda_arr, mu_arr = [], []
    for Xtrain in train_loader:
        if args['probType'] == 'acopf57':
            out_feature_mu = 142
            out_feature_lambda = 114
        elif args['probType'] == 'acopf118':
            out_feature_mu = 452
            out_feature_lambda = 236
        elif args['probType'] == 'simple':
            out_feature_mu = args['simpleIneq']
            out_feature_lambda = args['simpleEq']
        elif args['probType'] == 'nonconvex':
            out_feature_mu = args['nonconvexIneq']
            out_feature_lambda = args['nonconvexEq']
        lambda_arr.append((torch.zeros((Xtrain[0].shape[0], out_feature_lambda))).to(DEVICE))
        mu_arr.append((torch.zeros((Xtrain[0].shape[0], out_feature_mu))).to(DEVICE))

    for k in range(args['kEpochs']):
        v_prev = v_k
        for i in range(nepochs):
            epoch_stats = {}

            # Get valid loss
            solver_net.eval()
            for Xvalid in valid_loader:
                Xvalid = Xvalid[0].to(DEVICE)
                eval_net(data, Xvalid, solver_net, args, 'valid', epoch_stats)

            # Get test loss
            solver_net.eval()
            for Xtest in test_loader:
                Xtest = Xtest[0].to(DEVICE)
                eval_net(data, Xtest, solver_net, args, 'test', epoch_stats)

            # Get train loss
            solver_net.train()
            index = 0
            for Xtrain in train_loader:
                Xtrain = Xtrain[0].to(DEVICE)
                start_time = time.time()
                solver_opt.zero_grad()
                Yhat_train = solver_net(Xtrain)
                Ynew_train = grad_steps(data, Xtrain, Yhat_train, args)
                train_loss = total_loss(data, Xtrain, Ynew_train, mu_arr[index], lambda_arr[index], rho, args)
                train_loss.sum().backward()
                solver_opt.step()
                solver_net._modules['input_layer'].apply(constraints)
                solver_net._modules['hidden_layer'].apply(constraints)
                solver_net._modules['output_layer'].apply(constraints)
                train_time = time.time() - start_time
                dict_agg(epoch_stats, 'train_loss', train_loss.detach().cpu().numpy())
                dict_agg(epoch_stats, 'train_time', train_time, op='sum')
                index += 1
            info = 'Epoch {}: train loss {:.4f}, eval {:.4f}, dist {:.4f}, ineq max {:.4f}, ineq mean {:.4f}, eq max {:.4f}, eq mean {:.4f}, time {:.4f}'.format(
                i, np.mean(epoch_stats['train_loss']), np.mean(epoch_stats['valid_eval']),
                np.mean(epoch_stats['valid_dist']), np.mean(epoch_stats['valid_ineq_max']),
                np.mean(epoch_stats['valid_ineq_mean']), np.mean(epoch_stats['valid_eq_max']),
                np.mean(epoch_stats['valid_eq_mean']), np.mean(epoch_stats['valid_time']))

            print(info)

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
                    torch.save(solver_net.state_dict(), f)
        solver_net.eval()
        index = 0
        for Xtrain in train_loader:
            mu = mu_arr[index].detach().clone()
            lambda_ = lambda_arr[index].detach().clone()
            Xtrain = Xtrain[0].to(DEVICE)
            Yhat_train = solver_net(Xtrain)
            Ynew_train, _ = grad_steps_all(data, Xtrain, Yhat_train, args)
            ineq_res = data.ineq_dist(Xtrain, Ynew_train)
            eq_res = data.eq_resid(Xtrain, Ynew_train)
            mu = torch.clamp(mu + rho * ineq_res, min=0)
            lambda_ = lambda_ + rho * eq_res
            mu_arr[index] = mu.detach().clone()
            lambda_arr[index] = lambda_.detach().clone()
            violation = compute_violation(data, Xtrain, Ynew_train, mu_arr[index], rho)
            # 更新最大违反值
            v_k = max(v_k, violation.item())
            index += 1
        if k >= 1:
            rho = update_rho(rho, rho_max, alpha, tau, v_k, v_prev, args)

    with open(os.path.join(save_dir, 'stats.dict'), 'wb') as f:
        pickle.dump(stats, f)
    with open(os.path.join(save_dir, 'solver_net.dict'), 'wb') as f:
        torch.save(solver_net.state_dict(), f)
    return solver_net, stats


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
def eval_net(data, X, solver_net, args, prefix, stats):
    eps_converge = args['corrEps']
    make_prefix = lambda x: "{}_{}".format(prefix, x)

    start_time = time.time()
    Y = solver_net(X)
    base_end_time = time.time()

    Ycorr, steps = grad_steps_all(data, X, Y, args)
    end_time = time.time()

    Ynew = grad_steps(data, X, Y, args)
    raw_end_time = time.time()

    dict_agg(stats, make_prefix('time'), end_time - start_time, op='sum')
    dict_agg(stats, make_prefix('steps'), np.array([steps]))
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


def total_loss(data, X, Y, mu, lambda_, rho, args):
    obj_cost = data.obj_fn(Y)
    ineq_res = data.ineq_dist(X, Y)
    eq_res = data.eq_resid(X, Y)
    ineq_penalty = torch.sum(torch.clamp(ineq_res, min=0) ** 2, dim=1)
    eq_penalty = torch.sum(eq_res ** 2, dim=1)
    ineq_cost = torch.sum(mu * ineq_res, dim=1)
    eq_cost = torch.sum(lambda_ * eq_res, dim=1)
    return obj_cost + args['softWeight'] * (ineq_cost + eq_cost + (rho / 2) * (ineq_penalty + eq_penalty))


def grad_steps(data, X, Y, args):
    take_grad_steps = args['useTrainCorr']
    if take_grad_steps:
        lr = args['corrLr']
        num_steps = args['corrTrainSteps']
        momentum = args['corrMomentum']
        partial_var = args['useCompl']
        partial_corr = True if args['corrMode'] == 'partial' else False
        if partial_corr and not partial_var:
            assert False, "Partial correction not available without completion."
        Y_new = Y
        old_Y_step = 0
        for i in range(num_steps):
            ineq_step = data.ineq_grad(X, Y_new)
            eq_step = data.eq_grad(X, Y_new)
            if args['useCompl'] and args['probType'] == 'acopf118':
                Y_step = ineq_step
            elif args['useCompl']:
                Y_step = data.ineq_partial_grad(X, Y_new)
            else:
                Y_step = ineq_step + 2 * eq_step

            new_Y_step = lr * Y_step + momentum * old_Y_step
            Y_new = Y_new - new_Y_step

            old_Y_step = new_Y_step

        return Y_new
    else:
        return Y


# Used only at test time, so let PyTorch avoid building the computational graph
def grad_steps_all(data, X, Y, args):
    take_grad_steps = args['useTestCorr']
    if take_grad_steps:
        lr = args['corrLr']
        eps_converge = args['corrEps']
        max_steps = args['corrTestMaxSteps']
        num_steps = args['corrTrainSteps']
        momentum = args['corrMomentum']
        partial_var = args['useCompl']
        partial_corr = True if args['corrMode'] == 'partial' else False
        if partial_corr and not partial_var:
            assert False, "Partial correction not available without completion."
        Y_new = Y
        i = 0
        old_Y_step = 0
        with torch.no_grad():
            for i in range(num_steps):
                ineq_step = data.ineq_grad(X, Y_new)
                eq_step = data.eq_grad(X, Y_new)
                if args['useCompl'] and args['probType'] == 'acopf118':
                    Y_step = ineq_step
                elif args['useCompl']:
                    Y_step = data.ineq_partial_grad(X, Y_new)
                else:
                    Y_step = ineq_step + 2 * eq_step

                new_Y_step = lr * Y_step + momentum * old_Y_step
                Y_new = Y_new - new_Y_step

                old_Y_step = new_Y_step

        return Y_new, i
    else:
        return Y, 0


######### Models

class NNSolver(nn.Module):
    def __init__(self, data, args):
        super().__init__()
        self._data = data
        self._args = args
        output_dim = data.ydim - data.nknowns
        if self._args['useCompl']:
            output_dim = output_dim - data.neq

        self.input_layer = nn.Linear(data.xdim, self._args['hiddenSize'], bias=False)
        self.hidden_layer = nn.Linear(self._args['hiddenSize'], self._args['hiddenSize'], bias=False)
        self.output_layer = nn.Linear(self._args['hiddenSize'], output_dim, bias=False)
        self.passthrough_layer = nn.Linear(data.xdim, self._args['hiddenSize'])
        self.passthrough_output_layer = nn.Linear(data.xdim, output_dim)

    def forward(self, x):
        zx1 = nn.ReLU()(self.input_layer(x))
        pass1 = self.passthrough_layer(x)
        pass2 = self.passthrough_output_layer(x)
        zx2 = nn.ReLU()(self.hidden_layer(zx1) + pass1)
        zx3 = self.output_layer(zx2) + pass2
        if self._args['useCompl']:
            if 'acopf' in self._args['probType']:
                zx3 = nn.Sigmoid()(zx3)  # used to interpolate between max and min values
            return self._data.complete_partial(x, zx3)
        else:
            return self._data.process_output(x, zx3)


class weightConstraint():
    def __init__(self):
        pass

    def __call__(self, module):
        if hasattr(module, 'weight'):
            w = module.weight.data
            w = w.clamp(0.0, 100.0)
            module.weight.data = w

if __name__ == '__main__':
    main()