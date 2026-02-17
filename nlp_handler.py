"""
NLP-"Handler" Class
This class transforms the do_mpc NLP formulation to standard form and provides symbolic expressions and functions.
Furthermore, it provides the functions necessary to evaluate the KKT conditions, the Fischer-Burmeister function and the corresponding derivatives as well as Jacobian-vector products and vector-Jacobian products.
"""

# imports
import casadi as ca
import copy
import numpy as np
from typing import List, Dict, Tuple, Union, Optional, Any


# NLP Handler Class
class NLPHandler():
    def __init__(self, data):
        p_sym = ca.SX(data.p.cpu().numpy())
        Q_sym = ca.SX(data.Q.cpu().numpy())
        A_sym = ca.SX(data.A.cpu().numpy())
        h_sym = ca.SX(data.h.cpu().numpy())
        G_sym = ca.SX(data.G.cpu().numpy())
        self.setup_sym_expressions(p_sym, Q_sym, A_sym, h_sym, G_sym)


    def setup_sym_expressions(self, P_sym, Q_sym, A_sym, h_sym, G_sym):
        n_y, n_h, n_g, n_x = 100, 50, 50, 50

        n_z = n_y + n_g + n_h
        y_sym = ca.SX.sym("y_sym", n_y)
        x_sym = ca.SX.sym("x_sym", n_x)

        ineq_sym = G_sym @ y_sym - h_sym
        eq_sym = x_sym - A_sym @ y_sym

        f_sym = 0.5 * (y_sym.T @ Q_sym) @ y_sym + P_sym.T @ y_sym

        nu_sym = ca.SX.sym("nu_sym", n_h)
        lambda_sym = ca.SX.sym("lambda_sym", n_g)
        z_sym = ca.vertcat(y_sym, lambda_sym, nu_sym)

        # Lagrangian
        L_sym = f_sym + lambda_sym.T @ ineq_sym + nu_sym.T @ eq_sym
        self.f_func = ca.Function("L", [z_sym, x_sym], [L_sym], ["z", "x"], ["L"])

        # Stationarity
        dL_dy_sym = ca.gradient(L_sym, y_sym)
        self.dL_dy_func = ca.Function("dL_dy", [z_sym, x_sym], [dL_dy_sym], ["z", "x"], ["dL_dy"])

        # Bound Functions (primal and dual feasibility of inequalities)
        ineq_bound_sym = ca.fmax(0, ineq_sym)  # g<=0 --> lambda>=0
        self.g_bound_func = ca.Function("g_tilde", [z_sym, x_sym], [ineq_bound_sym], ["z", "x"], ["dL_dlambda"])

        lambda_bound_sym = ca.fmin(0, lambda_sym)
        self.lambda_bound_func = ca.Function("lambda_tilde", [z_sym, x_sym], [lambda_bound_sym], ["z", "x"],
                                             ["lambda_bound"])

        # Complementary Slackness
        comp_slack_sym = lambda_sym * ineq_sym
        self.comp_slack_func = ca.Function("comp_slack", [z_sym, x_sym], [comp_slack_sym], ["z", "x"], ["comp_slack"])

        # KKT Conditions
        KKT_sym = ca.vertcat(dL_dy_sym, eq_sym, ineq_bound_sym, lambda_bound_sym, comp_slack_sym)
        self.KKT_func = ca.Function("KKT", [z_sym, x_sym], [KKT_sym], ["z", "x"], ["KKT"])


        #### FISCHER-BURMEISTER FUNCTION ####
        eps_sym = ca.SX.sym("eps_sym", 1)
        fb_sym = lambda_sym - ineq_sym - ca.sqrt(lambda_sym ** 2 + ineq_sym ** 2 + eps_sym ** 2)
        self.fb_func = ca.Function("fb", [z_sym, x_sym, eps_sym], [fb_sym], ["z", "x", "eps"], ["fb"])

        F_FB_sym = ca.vertcat(dL_dy_sym, eq_sym, fb_sym)
        self.F_FB_func = ca.Function("F_FB", [z_sym, x_sym, eps_sym], [F_FB_sym],
                                     ["z", "x", "eps"], ["F_FB"])

        dz_sym = ca.SX.sym("dz_sym", n_z)  # Solver Step
        g_k_sym = ca.jtimes(F_FB_sym, z_sym, dz_sym, False)  # JVP of Gradient of F_FB and Step

        F_tilde_sym = F_FB_sym + g_k_sym  # (= Fk+DFk*dzk) F_tilde at iteration k = Linear Prediction of KKT Error at iteration k+1
        V_tilde_sym = 0.5 * F_tilde_sym.T @ F_tilde_sym  # ||Fk+DFk*dzk|| - Norm: Linear Prediction of Loss at iteration k+1

        d_k_sym = ca.jtimes(F_FB_sym, z_sym, F_tilde_sym, True)  # (= F_tilde*DF) VJP of Gradient of F_FB and Linear Prediction of KKT Error at iteration k+1

        V_pred_sym = 0.5 * F_FB_sym.T @ F_FB_sym

        F_pred_sym = F_FB_sym + ca.jtimes(F_FB_sym, z_sym, 0*z_sym, False)

        # d_k_pred_sym = F_FB_sym # ca.jtimes(F_FB_sym, z_sym, F_pred_sym, True)
        d_k_pred_sym = ca.jtimes(F_FB_sym, z_sym, F_pred_sym, True)

        self.d_k_pred_func = ca.Function("d_k", [z_sym, x_sym, eps_sym], [d_k_pred_sym],
                                    ["z", "x", "eps"], ["d_k"])

        self.F_tilde_func = ca.Function("F_tilde", [z_sym, x_sym, eps_sym, dz_sym], [F_tilde_sym],
                                        ["z", "x", "eps", "dz"], ["F_tilde"])

        self.V_tilde_func = ca.Function("V_tilde", [z_sym, x_sym, eps_sym, dz_sym], [V_tilde_sym],
                                        ["z", "x", "eps", "dz"], ["V_tilde"])

        self.V_pred_func = ca.Function("V_tilde", [z_sym, x_sym, eps_sym], [V_pred_sym],
                                        ["z", "x", "eps"], ["V_pred"])

        self.d_k_func = ca.Function("d_k", [z_sym, x_sym, eps_sym, dz_sym], [d_k_sym],
                                    ["z", "x", "eps", "dz"], ["d_k"])
        self.g_k_func = ca.Function("g_k", [z_sym, x_sym, eps_sym, dz_sym], [g_k_sym],
                                    ["z", "x", "eps", "dz"], ["g_k"])

    def setup_batch_functions(self, N, N_threads=1):

        self.F_FB_batch_func = self.F_FB_func.map(N, "thread", N_threads)
        self.F_tilde_batch_func = self.F_tilde_func.map(N, "thread", N_threads)

        self.V_tilde_batch_func = self.V_tilde_func.map(N, "thread", N_threads)

        self.V_pred_batch_func = self.V_pred_func.map(N, "thread", N_threads)

        self.d_k_batch_func = self.d_k_func.map(N, "thread", N_threads)

        self.d_k_pred_batch_func = self.d_k_pred_func.map(N, "thread", N_threads)

        self.KKT_batch_func = self.KKT_func.map(N, "thread", N_threads)



