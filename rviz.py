import pandas as pd
import numpy as np
import os
import pickle


def get_latex(df):
    print(df.to_latex().replace('\$', '$'))


def get_results_table(results_dict, metrics, keep_methods):
    d = {}
    missing_methods = []
    for method in keep_methods:
        if method in results_dict:
            d[method] = ['{:.3f} ({:.3f})'.format(*results_dict[method][metric]) for metric in metrics]
        else:
            missing_methods.append(method)
    df = pd.DataFrame.from_dict(d, orient='index')
    df.columns = metrics
    df.index.names = ['alg']
    if len(missing_methods) > 0:
        print('missing methods: {}'.format(missing_methods))
    return df.loc[[x for x in keep_methods if x not in missing_methods]], missing_methods


def get_full_results_table(results_dict, exper_type, num=5):
    pd.set_option('display.max_rows', 500)
    pd.set_option('display.max_columns', 500)
    pd.set_option('display.width', 1000)
    metrics = ['test_eval',
               'test_eq_max', 'test_eq_mean',
               'test_ineq_max', 'test_ineq_mean',
               'test_time']
    metrics_raw = [x.replace('test_', 'test_raw_') for x in metrics]
    metrics_renaming = ['Obj. value',
                        'Max eq viol.', 'Mean eq viol.',
                        'Max ineq viol.', 'Mean ineq viol.',
                        'Time']

    nn_methods = ['ALMmethod', 'ALMmethod_no_grad', 'ALMmethod_with_cvx', 'ALMmethod_with_grad',
                  'ALMmethod_with_step', 'ALMmethod_with_grad_cvx', 'LISCOmethod',
                  'PDLmethod', 'method', 'method_no_compl', 'method_no_corr', 'method_no_soft',
                  'baseline_nn', 'baseline_eq_nn']
    opt_methods = dict([
        ('simple', ['osqp', 'qpth']), ('nonconvex', ['ipopt']), ('acopf', ['pypower'])
    ])
    opt_methods_list = ['baseline_opt_{}'.format(x) for x in opt_methods[exper_type]]
    methods_renaming_dict = dict((
        ('LISCOmethod', 'LISCO Network'),
        ('PDLmethod', 'Prime Dual Network'),
        ('ALMmethod', 'ALM Network'),
        ('ALMmethod_with_grad', 'ALM Network w grad'),
        ('ALMmethod_no_grad', 'ALM Network w/o grad'),
        ('ALMmethod_with_cvx', 'ALM Network w cvx'),
        ('ALMmethod_with_step', 'ALM Network w step'),
        ('ALMmethod_with_grad_cvx', 'ALM Network w grad cvx'),
        ('method', 'DC3'),
        ('method_no_compl', 'DC3, $\neq$'),
        ('method_no_corr', 'DC3, $\not\leq$ train'),
        ('method_no_corr-noTestCorr', 'DC3, $\not\leq$ train/test'),
        ('method_no_soft', 'DC3, no soft loss'),
        ('baseline_nn-noTestCorr', 'NN'),
        ('baseline_nn', 'NN, $\leq$ test'),
        ('baseline_eq_nn-noTestCorr', 'Eq.~NN'),
        ('baseline_eq_nn', 'Eq.~NN, $\leq$ test'),
        ('baseline_opt_osqp', 'Optimizer (OSQP)'),
        ('baseline_opt_qpth', 'Optimizer (qpth)'),
        ('baseline_opt_ipopt', 'Optimizer (IPOPT)'),
        ('baseline_opt_pypower', 'Optimizer (PYPOWER)')
    ))
    pd.set_option('display.max_columns', 1000)
    df1, missing_methods = get_results_table(results_dict, metrics, nn_methods + opt_methods_list)
    df2, missing_methods_2 = get_results_table(results_dict, metrics_raw, nn_methods)
    df2.columns = metrics
    df2.index = ['{}-noTestCorr'.format(x) for x in df2.index]

    missing_methods = missing_methods + ['{}-noTestCorr'.format(x) for x in missing_methods_2]

    all_results = pd.concat([df1, df2])
    results_ordering = opt_methods_list + ['ALMmethod', 'ALMmethod_no_grad', 'ALMmethod_with_grad',
                                           'ALMmethod_with_cvx', 'ALMmethod_with_step', 'ALMmethod_with_grad_cvx',
                                           'LISCOmethod',
                                           'PDLmethod', 'method', 'method_no_compl', 'method_no_corr',
                                           'method_no_corr-noTestCorr',
                                           'method_no_soft', 'baseline_nn-noTestCorr', 'baseline_nn',
                                           'baseline_eq_nn-noTestCorr',
                                           'baseline_eq_nn']

    all_results = all_results.loc[[x for x in results_ordering if x not in missing_methods]]
    all_results.index = [methods_renaming_dict[x] for x in all_results.index]
    all_results.columns = metrics_renaming

    return all_results


def get_comparison_table(all_stats, experiments, metrics, keep_methods):
    d = {}
    for method in keep_methods:
        for metric in metrics:
            d[(method, metric)] = {}
            for experiment in experiments:
                d[(method, metric)][experiment] = '{:.2f} ({:.2f})'.format(*all_stats[experiment][method][metric])
        df = pd.DataFrame.from_dict(d, orient='index')
    df.index.names = ['Alg', 'Metric']
    return df.iloc[df.index.isin(keep_methods, 'Alg')]


def get_nonconvex_comparison_table(all_stats, vary_across):
    assert vary_across in ['ineq', 'eq'], 'vary_across should be in [ineq, eq]'
    if vary_across == 'ineq':
        experiments = ['nonconvex_ineq10_eq50', 'nonconvex_ineq30_eq50', 'nonconvex_ineq50_eq50',
                       'nonconvex_ineq70_eq50',
                       'nonconvex_ineq90_eq50']
        experiments_renaming = ['10', '30', '50', '70', '90']
    else:
        experiments = ['nonconvex_ineq50_eq10', 'nonconvex_ineq50_eq30', 'nonconvex_ineq50_eq50',
                       'nonconvex_ineq50_eq70',
                       'nonconvex_ineq50_eq90']
        experiments_renaming = ['10', '30', '50', '70', '90']

    methods = ['method', 'ALMmethod_no_grad', 'ALMmethod_with_cvx', 'ALMmethod_with_grad', 'ALMmethod_with_grad_cvx']
    methods_renaming_dict = dict((
        ('method', 'DC3'),
        ('ALMmethod', 'ALM Network'),
        ('ALMmethod_with_grad', 'ALM Network w grad'),
        ('ALMmethod_no_grad', 'ALM Network w/o grad'),
        ('ALMmethod_with_cvx', 'ALM Network w cvx'),
        ('ALMmethod_with_step', 'ALM Network w step'),
        ('ALMmethod_with_grad_cvx', 'ALM Network w grad cvx'),
        ('baseline_opt_osqp', 'Optimizer (OSQP)'),
        ('baseline_opt_qpth', 'Optimizer (qpth)'),
        ('baseline_opt_ipopt', 'Optimizer (IPOPT)'),
        ('baseline_opt_pypower', 'Optimizer (PYPOWER)')
    ))

    metrics = ['test_eval', 'test_eq_max', 'test_ineq_max']
    metrics_renaming_dict = dict(
        (('test_eval', 'Obj. val.'), ('test_eq_max', 'Max eq.'), ('test_ineq_max', 'Max ineq.')))
    clean_metrics = [metrics_renaming_dict[x] for x in metrics]
    metrics_raw = [x.replace('test_', 'test_raw_') if 'time' not in x else x for x in metrics]

    df1 = get_comparison_table(all_stats, experiments, metrics, methods)
    df1 = df1.reset_index()
    df1['Metric'] = df1['Metric'].str.replace('_obj_val', '_eval')  # make naming consistent
    df1 = df1.set_index(['Alg', 'Metric'])

    df2 = get_comparison_table(all_stats, experiments, metrics_raw, methods[:-1])
    df2.columns = experiments
    df2 = df2.reset_index()
    df2['Alg'] = ['{}-noTestCorr'.format(x) for x in df2['Alg']]
    df2['Metric'] = df2['Metric'].str.replace('raw_', '')  # make naming consistent
    df2 = df2.set_index(['Alg', 'Metric'])

    all_results = pd.concat([df1, df2])
    results_ordering = ['method', 'ALMmethod_no_grad', 'ALMmethod_with_grad', 'ALMmethod_with_cvx',
                        'ALMmethod_with_grad_cvx']
    clean_results_ordering = [methods_renaming_dict[x] for x in results_ordering]
    all_results = all_results.iloc[all_results.index.isin(results_ordering, 'Alg')]
    all_results = all_results.reindex(pd.MultiIndex.from_product([results_ordering, metrics], names=['Alg', 'Metric']))
    all_results = all_results.reset_index()
    all_results['Alg'] = [methods_renaming_dict[x] for x in all_results['Alg']]
    all_results['Metric'] = [metrics_renaming_dict[x] for x in all_results['Metric']]
    all_results = all_results.set_index(['Alg', 'Metric'])
    all_results.columns = experiments_renaming
    all_results = all_results.reindex(
        pd.MultiIndex.from_product([clean_results_ordering, clean_metrics]))  # remove names

    return all_results


def get_simple_comparison_table(all_stats, vary_across):
    assert vary_across in ['ineq', 'eq'], 'vary_across should be in [ineq, eq]'

    if vary_across == 'ineq':
        experiments = ['simple_ineq10_eq50', 'simple_ineq30_eq50', 'simple_ineq50_eq50', 'simple_ineq70_eq50',
                       'simple_ineq90_eq50']
        experiments_renaming = ['10', '30', '50', '70', '90']
    else:
        experiments = ['simple_ineq50_eq10', 'simple_ineq50_eq30', 'simple_ineq50_eq50', 'simple_ineq50_eq70',
                       'simple_ineq50_eq90']
        experiments_renaming = ['10', '30', '50', '70', '90']

    methods = ['method', 'ALMmethod_no_grad', 'ALMmethod_with_cvx', 'ALMmethod_with_grad', 'ALMmethod_with_grad_cvx']
    methods_renaming_dict = dict((
        ('method', 'DC3'),
        ('ALMmethod', 'ALM Network'),
        ('ALMmethod_with_grad', 'ALM Network w grad'),
        ('ALMmethod_no_grad', 'ALM Network w/o grad'),
        ('ALMmethod_with_cvx', 'ALM Network w cvx'),
        ('ALMmethod_with_step', 'ALM Network w step'),
        ('ALMmethod_with_grad_cvx', 'ALM Network w grad cvx'),
        ('baseline_opt_osqp', 'Optimizer (OSQP)'),
        ('baseline_opt_qpth', 'Optimizer (qpth)'),
        ('baseline_opt_ipopt', 'Optimizer (IPOPT)'),
        ('baseline_opt_pypower', 'Optimizer (PYPOWER)')
    ))

    metrics = ['test_eval', 'test_eq_max', 'test_ineq_max']
    metrics_renaming_dict = dict(
        (('test_eval', 'Obj. val.'), ('test_eq_max', 'Max eq.'), ('test_ineq_max', 'Max ineq.')))
    clean_metrics = [metrics_renaming_dict[x] for x in metrics]
    metrics_raw = [x.replace('test_', 'test_raw_') if 'time' not in x else x for x in metrics]

    df1 = get_comparison_table(all_stats, experiments, metrics, methods)
    df1 = df1.reset_index()
    df1['Metric'] = df1['Metric'].str.replace('_obj_val', '_eval')  # make naming consistent
    df1 = df1.set_index(['Alg', 'Metric'])

    df2 = get_comparison_table(all_stats, experiments, metrics_raw, methods[:-1])
    df2.columns = experiments
    df2 = df2.reset_index()
    df2['Alg'] = ['{}-noTestCorr'.format(x) for x in df2['Alg']]
    df2['Metric'] = df2['Metric'].str.replace('raw_', '')  # make naming consistent
    df2 = df2.set_index(['Alg', 'Metric'])

    all_results = pd.concat([df1, df2])
    results_ordering = ['method', 'ALMmethod_no_grad', 'ALMmethod_with_grad', 'ALMmethod_with_cvx',
                        'ALMmethod_with_grad_cvx']
    clean_results_ordering = [methods_renaming_dict[x] for x in results_ordering]
    all_results = all_results.iloc[all_results.index.isin(results_ordering, 'Alg')]
    all_results = all_results.reindex(pd.MultiIndex.from_product([results_ordering, metrics], names=['Alg', 'Metric']))
    all_results = all_results.reset_index()
    all_results['Alg'] = [methods_renaming_dict[x] for x in all_results['Alg']]
    all_results['Metric'] = [metrics_renaming_dict[x] for x in all_results['Metric']]
    all_results = all_results.set_index(['Alg', 'Metric'])
    all_results.columns = experiments_renaming
    all_results = all_results.reindex(
        pd.MultiIndex.from_product([clean_results_ordering, clean_metrics]))  # remove names

    return all_results


if __name__ == '__main__':
    with open('results_summary.dict', 'rb') as f:
        stats = pickle.load(f)
    # df_simple_5050 = get_full_results_table(stats['simple_ineq50_eq50'], exper_type='simple')
    # print(df_simple_5050)
    # df_nonconvex = get_full_results_table(stats['nonconvex'], exper_type='nonconvex')
    # print(df_nonconvex)
    # df_acopf = get_full_results_table(stats['acopf57'], exper_type='acopf')
    # print(df_acopf)
    df_acopf = get_full_results_table(stats['acopf118'], exper_type='acopf')
    print(df_acopf)
    # df_simple_varyeq = get_simple_comparison_table(stats, 'eq')
    # print(df_simple_varyeq)
    # df_simple_varyineq = get_simple_comparison_table(stats, 'ineq')
    # print(df_simple_varyineq)

    # df_nonconvex_varyeq = get_nonconvex_comparison_table(stats, 'eq')
    # print(df_nonconvex_varyeq)
    # df_nonconvex_varyineq = get_nonconvex_comparison_table(stats, 'ineq')
    # print(df_nonconvex_varyineq)

    # get_latex(df_simple_5050)