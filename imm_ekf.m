classdef imm_ekf < handle
%IMM_EKF Interacting multiple model filter with EKF measurement updates.
%
%   This implements the IMM-EKF used by Zhu et al. (2025) for cognitive-radar
%   target tracking.  The target state is
%
%       x = [x; vx; ax; y; vy; ay]
%
%   and the three motion models are constant velocity (CV), constant
%   acceleration (CA), and coordinated turn (CT).  The measurement is
%
%       z = [range; range_rate; azimuth]
%
%   with an extended-Kalman measurement Jacobian.
%
%   Usage:
%       cfg = imm_ekf.default_cfg();
%       f = imm_ekf(cfg);
%       est = f.step(z, R);
%
%       imm_ekf.demo();          % closed-loop demo using the full project
%
%   Set cfg.guidance to 'PEC' (expected posterior covariance) or 'PBCRLB'
%   (prediction Bayesian Cramer-Rao lower bound).  Set cfg.detection.enable
%   to true to include the waveform-dependent detection model of Zhu et al.
%   (2023).  Clutter/PDA association is intentionally not implemented.
%
%   Reference:
%       P. Zhu, X. Si, J. Han, and J. Liang, "Nonlinear Waveform Sensing for
%       Cognitive Radar Based on Reinforcement Learning," IEEE JSTARS, 2025.

    properties
        cfg          % configuration struct
        models       % 1-by-3 struct array: name, F, Q, x, P, J
        mu           % current model probabilities (3-by-1)
        x            % fused state estimate (6-by-1)
        P            % fused state covariance (6-by-6)
    end

    methods
        function obj = imm_ekf(cfg)
            if nargin < 1 || isempty(cfg)
                cfg = imm_ekf.default_cfg();
            end

            obj.cfg = imm_ekf.fill_cfg(cfg);
            obj.models = imm_ekf.build_models(obj.cfg);

            obj.mu = obj.cfg.mu0(:);
            obj.mu = obj.mu / sum(obj.mu);

            obj.x = obj.cfg.x0(:);
            obj.P = imm_ekf.symmetrize(obj.cfg.P0);

            for i = 1:numel(obj.models)
                obj.models(i).x = obj.x;
                obj.models(i).P = obj.P;
                obj.models(i).J = imm_ekf.inv_spd(obj.P);
            end
        end

        function est = step(obj, z, R)
            %STEP Run one IMM prediction/update cycle.
            %
            %   est = f.step(z, R)
            %
            %   z : 3-by-1 measurement [range; range_rate; azimuth]
            %   R : 3-by-3 measurement covariance, or a scalar variance
            %
            %   In addition to the state estimate, this method propagates the
            %   per-model Bayesian information matrix (BIM) required by the
            %   PBCRLB guidance criterion.

            z = z(:);
            if numel(z) ~= 3
                error('imm_ekf:badMeasurement', ...
                    'Measurement z must have three elements [r; rdot; theta].');
            end

            if isscalar(R)
                R = R * eye(3);
            end
            if ~isequal(size(R), [3, 3])
                error('imm_ekf:badCovariance', ...
                    'Measurement covariance R must be 3-by-3 or scalar.');
            end
            R = imm_ekf.symmetrize(R);

            core = obj.predict_core();
            n = numel(obj.models);

            % ---- Per-model EKF measurement update ---------------------------
            x_upd = zeros(6, n);
            P_upd = zeros(6, 6, n);
            J_upd = zeros(6, 6, n);
            S_all = zeros(3, 3, n);
            innov_all = zeros(3, n);
            loglik = zeros(n, 1);

            eye6 = eye(6);
            R_inv = R \ eye(3);

            for i = 1:n
                x_pred = core.x_pred(:, i);
                P_pred = core.P_pred(:, :, i);
                H = core.H(:, :, i);

                S = H * P_pred * H' + R;
                S = imm_ekf.symmetrize(S);
                S_all(:, :, i) = S;

                K = P_pred * H' / S;

                [h, ~] = imm_ekf.measurement(x_pred, obj.cfg.radar_pos);
                nu = z - h;
                nu(3) = imm_ekf.wrap_angle(nu(3));
                innov_all(:, i) = nu;

                x_upd(:, i) = x_pred + K * nu;

                IKH = eye6 - K * H;
                P_upd(:, :, i) = IKH * P_pred;
                P_upd(:, :, i) = imm_ekf.symmetrize(P_upd(:, :, i));
                P_upd(:, :, i) = imm_ekf.ensure_psd(P_upd(:, :, i));

                % Bayesian information matrix update with the actual R.
                J_data = H' * (R_inv * H);
                J_upd(:, :, i) = core.J_pred(:, :, i) + J_data;
                J_upd(:, :, i) = imm_ekf.symmetrize(J_upd(:, :, i));
                J_upd(:, :, i) = imm_ekf.ensure_psd(J_upd(:, :, i));

                loglik(i) = -0.5 * (nu' * (S \ nu) + ...
                    imm_ekf.logdet(S) + 3 * log(2 * pi));
            end

            % ---- Model probability update ---------------------------------
            logw = log(max(core.cbar, realmin)) + loglik;
            logw_max = max(logw);

            if ~isfinite(logw_max)
                mu_new = ones(n, 1) / n;
            else
                w = exp(logw - logw_max);
                sw = sum(w);
                if sw <= 0 || ~isfinite(sw)
                    mu_new = ones(n, 1) / n;
                else
                    mu_new = w / sw;
                end
            end
            mu_new = max(mu_new, realmin);
            mu_new = mu_new / sum(mu_new);

            % ---- Store per-model results ----------------------------------
            for i = 1:n
                obj.models(i).x = x_upd(:, i);
                obj.models(i).P = P_upd(:, :, i);
                obj.models(i).J = J_upd(:, :, i);
            end
            obj.mu = mu_new;

            % ---- Fuse model estimates -------------------------------------
            x_fused = zeros(6, 1);
            for i = 1:n
                x_fused = x_fused + mu_new(i) * x_upd(:, i);
            end

            P_fused = zeros(6, 6);
            for i = 1:n
                dx = x_upd(:, i) - x_fused;
                P_fused = P_fused + ...
                    mu_new(i) * (P_upd(:, :, i) + dx * dx');
            end
            P_fused = imm_ekf.symmetrize(P_fused);
            P_fused = imm_ekf.ensure_psd(P_fused);

            obj.x = x_fused;
            obj.P = P_fused;

            % ---- Fuse the per-model BCRLBs ---------------------------------
            C_models = zeros(6, 6, n);
            C_fused = zeros(6, 6);
            for i = 1:n
                C_models(:, :, i) = imm_ekf.inv_spd(J_upd(:, :, i));
                C_fused = C_fused + mu_new(i) * C_models(:, :, i);
            end
            C_fused = imm_ekf.symmetrize(C_fused);
            C_fused = imm_ekf.ensure_psd(C_fused);

            est = core;
            est.x = x_fused;
            est.P = P_fused;
            est.mu = mu_new;
            est.x_models = x_upd;
            est.P_models = P_upd;
            est.J_models = J_upd;
            est.C_models = C_models;
            est.C = C_fused;
            est.S = S_all;
            est.innov = innov_all;
            est.loglik = loglik;
            est.BCRLB_pos = C_fused(1, 1) + C_fused(4, 4);
            est.BCRLB_vel = C_fused(2, 2) + C_fused(5, 5);
        end

        function est = predict(obj)
            %PREDICT Run one IMM prediction step without a measurement update.
            %
            %   Used for the optional missed-detection path.  The predicted
            %   state, covariance and BIM become the new model priors, and
            %   the model probabilities become the predicted probabilities
            %   cbar because no measurement likelihood is available.

            core = obj.predict_core();
            n = numel(obj.models);

            C_models = zeros(6, 6, n);
            C_fused = zeros(6, 6);
            for i = 1:n
                obj.models(i).x = core.x_pred(:, i);
                obj.models(i).P = core.P_pred(:, :, i);
                obj.models(i).J = core.J_pred(:, :, i);
                C_models(:, :, i) = imm_ekf.inv_spd(core.J_pred(:, :, i));
                C_fused = C_fused + core.cbar(i) * C_models(:, :, i);
            end
            C_fused = imm_ekf.symmetrize(C_fused);
            C_fused = imm_ekf.ensure_psd(C_fused);

            obj.mu = core.cbar;
            obj.x = core.x_pred_fused;
            obj.P = core.P_pred_fused;

            est = core;
            est.x = obj.x;
            est.P = obj.P;
            est.mu = obj.mu;
            est.x_models = core.x_pred;
            est.P_models = core.P_pred;
            est.J_models = core.J_pred;
            est.C_models = C_models;
            est.C = C_fused;
            est.S = [];
            est.innov = [];
            est.loglik = [];
            est.BCRLB_pos = C_fused(1, 1) + C_fused(4, 4);
            est.BCRLB_vel = C_fused(2, 2) + C_fused(5, 5);
        end

        function C = bcrlb(obj)
            %BCRLB Model-probability-weighted Bayesian CRLB at the current step.
            C = zeros(6);
            for i = 1:numel(obj.models)
                C = C + obj.mu(i) * imm_ekf.inv_spd(obj.models(i).J);
            end
            C = imm_ekf.symmetrize(C);
            C = imm_ekf.ensure_psd(C);
        end
    end

    methods (Access = private)
        function core = predict_core(obj)
            %PREDICT_CORE IMM mixing and per-model prediction (no update).

            n = numel(obj.models);

            % ---- Model prediction probabilities and mixing weights --------
            cbar = obj.cfg.Pi' * obj.mu;          % cbar(i) = sum_j Pi(j,i) mu(j)
            cbar = max(cbar, realmin);
            cbar = cbar / sum(cbar);

            mix = zeros(n, n);
            for i = 1:n
                for j = 1:n
                    mix(j, i) = obj.cfg.Pi(j, i) * obj.mu(j) / cbar(i);
                end
            end

            % ---- Mixed initial conditions ---------------------------------
            x0 = zeros(6, n);
            P0 = zeros(6, 6, n);
            for i = 1:n
                x0(:, i) = zeros(6, 1);
                for j = 1:n
                    x0(:, i) = x0(:, i) + mix(j, i) * obj.models(j).x;
                end

                P0(:, :, i) = zeros(6, 6);
                for j = 1:n
                    dx = obj.models(j).x - x0(:, i);
                    P0(:, :, i) = P0(:, :, i) + ...
                        mix(j, i) * (obj.models(j).P + dx * dx');
                end
                P0(:, :, i) = imm_ekf.symmetrize(P0(:, :, i));
                P0(:, :, i) = imm_ekf.ensure_psd(P0(:, :, i));
            end

            % ---- Per-model prediction -------------------------------------
            x_pred = zeros(6, n);
            P_pred = zeros(6, 6, n);
            H_all = zeros(3, 6, n);
            J_pred = zeros(6, 6, n);
            eye6 = eye(6);

            for i = 1:n
                F = obj.models(i).F;
                Q = obj.models(i).Q;

                x_pred(:, i) = F * x0(:, i);
                P_pred(:, :, i) = F * P0(:, :, i) * F' + Q;
                P_pred(:, :, i) = imm_ekf.symmetrize(P_pred(:, :, i));
                P_pred(:, :, i) = imm_ekf.ensure_psd(P_pred(:, :, i));

                [~, H] = imm_ekf.measurement(x_pred(:, i), obj.cfg.radar_pos);
                H_all(:, :, i) = H;

                if isfield(obj.models(i), 'J') && ~isempty(obj.models(i).J)
                    J_prev = obj.models(i).J;
                else
                    J_prev = imm_ekf.inv_spd(obj.models(i).P);
                end
                C_prev = imm_ekf.inv_spd(J_prev);
                J_pred(:, :, i) = imm_ekf.inv_spd(Q + F * C_prev * F');
                J_pred(:, :, i) = imm_ekf.symmetrize(J_pred(:, :, i));
                J_pred(:, :, i) = imm_ekf.ensure_psd(J_pred(:, :, i));
            end

            % ---- Fused prediction ------------------------------------------
            x_pred_fused = zeros(6, 1);
            for i = 1:n
                x_pred_fused = x_pred_fused + cbar(i) * x_pred(:, i);
            end

            P_pred_fused = zeros(6, 6);
            for i = 1:n
                dx = x_pred(:, i) - x_pred_fused;
                P_pred_fused = P_pred_fused + ...
                    cbar(i) * (P_pred(:, :, i) + dx * dx');
            end
            P_pred_fused = imm_ekf.symmetrize(P_pred_fused);
            P_pred_fused = imm_ekf.ensure_psd(P_pred_fused);

            core = struct();
            core.cbar = cbar;
            core.mix = mix;
            core.x0 = x0;
            core.P0 = P0;
            core.x_pred = x_pred;
            core.P_pred = P_pred;
            core.x_pred_fused = x_pred_fused;
            core.P_pred_fused = P_pred_fused;
            core.H = H_all;
            core.J_pred = J_pred;
        end
    end

    methods (Static)
        function cfg = default_cfg()
            %DEFAULT_CFG Default configuration matching the 2025 paper.
            cfg = struct();

            cfg.T = 0.1;
            cfg.radar_pos = [0; 0];
            cfg.c = 299792458;
            cfg.fc = 10.4e9;
            cfg.R0 = 7000;
            cfg.theta3dB = 3 * pi / 180;
            cfg.kappa = 10;
            cfg.eta_floor = 1e-12;
            cfg.range = 10000;

            % Markov model transition matrix: rows = from, cols = to.
            cfg.Pi = [0.96, 0.02, 0.02;
                      0.02, 0.96, 0.02;
                      0.02, 0.02, 0.96];

            cfg.mu0 = [1/3; 1/3; 1/3];
            cfg.x0 = [3010; 2; 0; 3010; 2; 0];
            cfg.P0 = diag([10^2, 2^2, 1^2, 10^2, 2^2, 1^2]);

            cfg.sigma_cv = 0.01;
            cfg.sigma_ca = 0.01;
            cfg.sigma_ct = 0.01;
            cfg.omega = -0.35;

            cfg.guidance = 'PEC';
            cfg.entropy = 'det';
            cfg.library = struct();

            % Optional target-detection model from Zhu et al. (2023).
            % PDA/clutter association is deliberately not implemented.
            cfg.detection = struct( ...
                'enable', false, ...
                'Pfa', 1e-3, ...
                'gate_factor', 3);

            cfg.rl = struct('alpha', 0.8, 'gamma', 0.5, ...
                            'zeta', 0.1, 'n_iter', 40);

            cfg.truth = struct( ...
                'x0', [3000; 0.1; 0; 3000; 0.1; 0], ...
                'accel', 10, ...
                'omega', -0.35, ...
                'stages', [0, 20, 40, 50], ...
                'q_scale', 0);

            cfg.demo = struct( ...
                'mc', 1, ...
                'seed', 1, ...
                'compare_fixed', true, ...
                'plot', true, ...
                'verbose', true, ...
                'initial_action', []);
        end

        function cfg = fill_cfg(cfg)
            %FILL_CFG Merge a partial cfg with the defaults.
            if nargin < 1 || isempty(cfg)
                cfg = imm_ekf.default_cfg();
            else
                cfg = imm_ekf.merge_structs(imm_ekf.default_cfg(), cfg);
            end
        end

        function [h, H] = measurement(x, radar_pos)
            %MEASUREMENT Nonlinear measurement [range; range_rate; azimuth].
            x = x(:);
            radar_pos = radar_pos(:);

            dx = x(1) - radar_pos(1);
            dy = x(4) - radar_pos(2);
            vx = x(2);
            vy = x(5);

            r2 = dx^2 + dy^2;
            r2_safe = max(r2, realmin);
            r = sqrt(r2_safe);

            h = [r;
                 (dx * vx + dy * vy) / r;
                 atan2(dy, dx)];

            if nargout > 1  % H is the jacobian of the measurement function
                H = zeros(3, 6);

                % d(range)/dx
                H(1, 1) = dx / r;
                H(1, 4) = dy / r;

                % d(range_rate)/dx
                r3 = r^3;
                H(2, 1) = vx / r - dx * (dx * vx + dy * vy) / r3;
                H(2, 2) = dx / r;
                H(2, 4) = vy / r - dy * (dx * vx + dy * vy) / r3;
                H(2, 5) = dy / r;

                % d(azimuth)/dx
                H(3, 1) = -dy / r2_safe;
                H(3, 4) = dx / r2_safe;
            end
        end

        function det = detection_model(action, cfg, range, S)
            %DETECTION_MODEL Waveform-dependent target detection model.
            %
            %   det = imm_ekf.detection_model(action, cfg, range)
            %   det = imm_ekf.detection_model(action, cfg, range, S)
            %
            %   Implements the detection threshold, average false-alarm
            %   probability and average detection probability of Eqs. (7)-(9)
            %   of Zhu et al. (2023).  This is a detection model only; no PDA
            %   association or clutter points are generated.
            %
            %   S is the innovation covariance used to size the rectangular
            %   validation gate.  If omitted, the measurement covariance R is
            %   used as a proxy.

            if nargin < 2 || isempty(cfg)
                cfg = imm_ekf.default_cfg();
            else
                cfg = imm_ekf.fill_cfg(cfg);
            end
            if nargin < 3 || isempty(range) || ~isfinite(range)
                range = cfg.range;
            end
            range = max(abs(range), 1e-6);

            R = waveform_library('covariance', action, cfg, range);
            if nargin < 4 || isempty(S)
                S = R;
            end
            S = imm_ekf.symmetrize(S);

            nz = 3;
            Pfa = max(cfg.detection.Pfa, realmin);
            gate_factor = max(cfg.detection.gate_factor, realmin);

            eta = max(cfg.R0^4 / range^4, cfg.eta_floor);
            alpha = (1 + eta) / eta;

            diagS = max(diag(S), realmin);
            logV = nz * log(2 * gate_factor) + 0.5 * sum(log(diagS));
            logB = -0.5 * (nz * log(2 * pi) + imm_ekf.logdet(R));

            % Solve Eq. (8) for A = (1 + eta) * mu_bar_BD.
            logA = ((alpha - 1) * logB - 0.5 * log(alpha) - ...
                    log(Pfa) - logV) / alpha;

            % Eq. (9).
            logPD = -(1 / eta) * logA + (alpha - 1) * logB - ...
                    0.5 * log(alpha);
            PD = exp(logPD);
            if ~isfinite(PD)
                PD = 0;
            end
            PD = min(max(PD, 0), 1);

            % Eq. (7) evaluated at the predicted measurement.
            logNpred = -0.5 * (nz * log(2 * pi) + imm_ekf.logdet(S));
            T_BD = ((1 + eta) / eta) * (logA + logNpred);

            det = struct();
            det.R = R;
            det.S = S;
            det.eta = eta;
            det.alpha = alpha;
            det.V = exp(logV);
            det.mu_bar_BD = exp(logA) / (1 + eta);
            det.P_D = PD;
            det.P_FA = Pfa;
            det.T_BD = T_BD;
            det.range = range;
        end

        function results = demo(cfg)
            %DEMO Closed-loop demo/self-test for the four-file project.
            if nargin < 1 || isempty(cfg)
                cfg = imm_ekf.default_cfg();
            end
            cfg = imm_ekf.fill_cfg(cfg);

            rng(cfg.demo.seed, 'twister');

            lib = waveform_library(cfg);
            fixed_idx = imm_ekf.fixed_action_index(lib);
            if ~isempty(cfg.demo.initial_action)
                initial_idx = cfg.demo.initial_action;
            else
                initial_idx = fixed_idx;
            end

            mc = max(1, round(cfg.demo.mc));
            fixed_trials = cell(1, mc);
            adaptive_trials = cell(1, mc);

            for m = 1:mc
                seed_m = cfg.demo.seed + m - 1;
                fixed_trials{m} = imm_ekf.run_trial( ...
                    cfg, lib, initial_idx, false, seed_m);
                if cfg.demo.compare_fixed
                    adaptive_trials{m} = imm_ekf.run_trial( ...
                        cfg, lib, initial_idx, true, seed_m);
                end
            end

            fixed = imm_ekf.aggregate_trials(fixed_trials);
            results = struct();
            results.cfg = cfg;
            results.library = lib;
            results.fixed = fixed;

            if cfg.demo.compare_fixed
                adaptive = imm_ekf.aggregate_trials(adaptive_trials);
                results.adaptive = adaptive;

                if cfg.demo.verbose
                    fprintf('\nIMM-EKF demo: %d trial(s), %d steps\n', ...
                        mc, numel(fixed.time));
                    fprintf('  Fixed GPLFM : ARMSE pos = %.3f m, vel = %.3f m/s\n', ...
                        mean(fixed.pos_rmse(2:end)), ...
                        mean(fixed.vel_rmse(2:end)));
                    fprintf('  %s-ERQL    : ARMSE pos = %.3f m, vel = %.3f m/s\n', ...
                        upper(char(cfg.guidance)), ...
                        mean(adaptive.pos_rmse(2:end)), ...
                        mean(adaptive.vel_rmse(2:end)));
                    if cfg.detection.enable
                        fprintf('  Mean P_D    : fixed %.3f, %s %.3f\n', ...
                            mean(fixed.pd(2:end), 'omitnan'), ...
                            upper(char(cfg.guidance)), ...
                            mean(adaptive.pd(2:end), 'omitnan'));
                        fprintf('  ALR         : fixed %.3f, %s %.3f\n', ...
                            fixed.alr, upper(char(cfg.guidance)), ...
                            adaptive.alr);
                    end
                end
            elseif cfg.demo.verbose
                fprintf('\nIMM-EKF demo: %d trial(s), %d steps\n', ...
                    mc, numel(fixed.time));
                fprintf('  Fixed GPLFM : ARMSE pos = %.3f m, vel = %.3f m/s\n', ...
                    mean(fixed.pos_rmse(2:end)), ...
                    mean(fixed.vel_rmse(2:end)));
            end

            if cfg.demo.plot
                imm_ekf.plot_results(results);
            end
        end
    end

    methods (Static, Access = private)
        function [F, Q] = cv_matrices(cfg)
            T = cfg.T;
            s = cfg.sigma_cv;

            Fax = [1, T, 0;
                   0, 1, 0;
                   0, 0, 1];

            % White-noise acceleration in each coordinate; the small
            % acceleration term keeps the 6-D covariance nonsingular.
            Qax = s^2 * [T^3/3, T^2/2, 0;
                         T^2/2, T,     0;
                         0,     0,     T];

            F = blkdiag(Fax, Fax);
            Q = blkdiag(Qax, Qax);
        end

        function [F, Q] = ca_matrices(cfg)
            T = cfg.T;
            s = cfg.sigma_ca;

            Fax = [1, T, T^2/2;
                   0, 1, T;
                   0, 0, 1];

            Qax = s^2 * [T^5/20, T^4/8, T^3/6;
                         T^4/8,  T^3/3, T^2/2;
                         T^3/6,  T^2/2, T];

            F = blkdiag(Fax, Fax);
            Q = blkdiag(Qax, Qax);
        end

        function [F4, Q4] = ct4_matrices(omega, T)
            if abs(omega * T) < 1e-9
                F4 = [1, T, 0, 0;
                      0, 1, 0, 0;
                      0, 0, 1, T;
                      0, 0, 0, 1];
                Q4 = [T^3/3, T^2/2, 0, 0;
                      T^2/2, T,     0, 0;
                      0,     0,     T^3/3, T^2/2;
                      0,     0,     T^2/2, T];
                return;
            end

            wT = omega * T;
            s = sin(wT);
            c = cos(wT);

            F4 = [1, s/omega, 0, -(1 - c)/omega;
                  0, c,       0, -s;
                  0, (1 - c)/omega, 1, s/omega;
                  0, s,       0, c];

            a = 2 * (wT - s) / omega^3;
            b = (1 - c) / omega^2;
            d = (wT - s) / omega^2;

            Q4 = [a, b,  0, d;
                  b, T, -d, 0;
                  0, -d, a, b;
                  d,  0, b, T];
        end

        function [F, Q] = ct_matrices(cfg)
            T = cfg.T;
            s = cfg.sigma_ct;

            [F4, Q4] = imm_ekf.ct4_matrices(cfg.omega, T);

            idx = [1, 2, 4, 5];       % [x, vx, y, vy] in the 6-D state
            F = eye(6);
            F(idx, idx) = F4;

            Q = zeros(6);
            Q(idx, idx) = s^2 * Q4;
            Q(3, 3) = s^2 * T;        % acceleration random walk
            Q(6, 6) = s^2 * T;
            Q = imm_ekf.symmetrize(Q);
        end

        function models = build_models(cfg)
            [Fcv, Qcv] = imm_ekf.cv_matrices(cfg);
            [Fca, Qca] = imm_ekf.ca_matrices(cfg);
            [Fct, Qct] = imm_ekf.ct_matrices(cfg);

            models = struct('name', {}, 'F', {}, 'Q', {}, 'x', {}, 'P', {}, 'J', {});
            models(1).name = 'CV';
            models(1).F = Fcv;
            models(1).Q = imm_ekf.ensure_psd(Qcv);
            models(2).name = 'CA';
            models(2).F = Fca;
            models(2).Q = imm_ekf.ensure_psd(Qca);
            models(3).name = 'CT';
            models(3).F = Fct;
            models(3).Q = imm_ekf.ensure_psd(Qct);

            P0 = imm_ekf.symmetrize(cfg.P0);
            J0 = imm_ekf.inv_spd(P0);
            for i = 1:numel(models)
                models(i).J = J0;
            end
        end

        function out = run_trial(cfg, actions, initial_idx, adaptive, seed)
            rng(seed, 'twister');

            filter = imm_ekf(cfg);
            if adaptive
                controller = control_decision(cfg, actions);
            end

            stages = cfg.truth.stages;
            K = round((stages(end) - stages(1)) / cfg.T);
            time = (0:K) * cfg.T;

            x_true = cfg.truth.x0(:);
            action_idx = initial_idx;

            x_true_hist = zeros(6, K + 1);
            x_est_hist = zeros(6, K + 1);
            x_true_hist(:, 1) = x_true;
            x_est_hist(:, 1) = filter.x;

            es_hist = zeros(K + 1, 1);
            if strcmpi(cfg.guidance, 'PBCRLB')
                es_hist(1) = control_decision.entropy(filter.bcrlb(), cfg.entropy);
            else
                es_hist(1) = control_decision.entropy(filter.P, cfg.entropy);
            end

            bcrlb_pos_hist = zeros(K + 1, 1);
            bcrlb_vel_hist = zeros(K + 1, 1);
            C0 = filter.bcrlb();
            bcrlb_pos_hist(1) = C0(1, 1) + C0(4, 4);
            bcrlb_vel_hist(1) = C0(2, 2) + C0(5, 5);

            pd_hist = nan(K + 1, 1);
            detected_hist = true(K + 1, 1);

            action_hist = zeros(K + 1, 1);
            lambda_hist = zeros(K + 1, 1);
            b_hist = zeros(K + 1, 1);
            type_hist = zeros(K + 1, 1);

            action_hist(1) = action_idx;
            lambda_hist(1) = actions(action_idx).lambda;
            b_hist(1) = actions(action_idx).b;
            type_hist(1) = actions(action_idx).type_index;

            for k = 1:K
                x_true = imm_ekf.propagate_truth(x_true, time(k + 1), cfg);

                r_true = norm(x_true([1, 4]) - cfg.radar_pos);
                R = waveform_library('covariance', actions(action_idx), ...
                    cfg, r_true);

                [h, ~] = imm_ekf.measurement(x_true, cfg.radar_pos);
                L = chol(R + 1e-12 * eye(3), 'lower');
                z = h + L * randn(3, 1);
                z(3) = imm_ekf.wrap_angle(z(3));

                detected = true;
                if cfg.detection.enable
                    [~, Hdet] = imm_ekf.measurement(filter.x, cfg.radar_pos);
                    Sdet = Hdet * filter.P * Hdet' + R;
                    det = imm_ekf.detection_model(actions(action_idx), ...
                        cfg, r_true, Sdet);
                    pd_hist(k + 1) = det.P_D;
                    detected = rand() <= det.P_D;
                end
                detected_hist(k + 1) = detected;

                if detected
                    est = filter.step(z, R);
                else
                    est = filter.predict();
                end

                x_true_hist(:, k + 1) = x_true;
                x_est_hist(:, k + 1) = est.x;
                if strcmpi(cfg.guidance, 'PBCRLB')
                    es_hist(k + 1) = control_decision.entropy(est.C, cfg.entropy);
                else
                    es_hist(k + 1) = control_decision.entropy(est.P, cfg.entropy);
                end
                bcrlb_pos_hist(k + 1) = est.BCRLB_pos;
                bcrlb_vel_hist(k + 1) = est.BCRLB_vel;

                if adaptive && k < K
                    [action_idx, ~] = controller.select(filter);
                end

                action_hist(k + 1) = action_idx;
                lambda_hist(k + 1) = actions(action_idx).lambda;
                b_hist(k + 1) = actions(action_idx).b;
                type_hist(k + 1) = actions(action_idx).type_index;
            end

            dpos = x_est_hist([1, 4], :) - x_true_hist([1, 4], :);
            dvel = x_est_hist([2, 5], :) - x_true_hist([2, 5], :);

            out = struct();
            out.time = time;
            out.x_true = x_true_hist;
            out.x_est = x_est_hist;
            out.pos_sq = sum(dpos.^2, 1).';
            out.vel_sq = sum(dvel.^2, 1).';
            out.es = es_hist;
            out.bcrlb_pos = bcrlb_pos_hist;
            out.bcrlb_vel = bcrlb_vel_hist;
            out.pd = pd_hist;
            out.detected = detected_hist;
            out.action_idx = action_hist;
            out.lambda = lambda_hist;
            out.b = b_hist;
            out.type_index = type_hist;
        end

        function x = propagate_truth(x, t, cfg)
            T = cfg.T;
            stages = cfg.truth.stages;

            if t <= stages(2)
                % Constant acceleration directed radially away from radar.
                u = x([1, 4]) - cfg.radar_pos;
                u = u / max(norm(u), realmin);
                a = cfg.truth.accel * u;

                x([1, 4]) = x([1, 4]) + T * x([2, 5]) + 0.5 * T^2 * a;
                x([2, 5]) = x([2, 5]) + T * a;
                x([3, 6]) = a;

            elseif t <= stages(3)
                % Coordinated turn on [x, vx, y, vy].
                [F4, ~] = imm_ekf.ct4_matrices(cfg.truth.omega, T);
                x([1, 2, 4, 5]) = F4 * x([1, 2, 4, 5]);
                x([3, 6]) = 0;

            else
                % Constant velocity.
                x([1, 4]) = x([1, 4]) + T * x([2, 5]);
                x([3, 6]) = 0;
            end

            if cfg.truth.q_scale > 0
                x([1, 2, 4, 5]) = x([1, 2, 4, 5]) + ...
                    sqrt(cfg.truth.q_scale) * randn(4, 1);
            end
        end

        function agg = aggregate_trials(trials)
            n = numel(trials);
            time = trials{1}.time;
            Kp1 = numel(time);

            pos_sq = zeros(Kp1, 1);
            vel_sq = zeros(Kp1, 1);
            es = zeros(Kp1, 1);
            bcrlb_pos = zeros(Kp1, 1);
            bcrlb_vel = zeros(Kp1, 1);
            lambda = zeros(Kp1, 1);
            b = zeros(Kp1, 1);
            type_index = zeros(Kp1, 1);
            action_idx = zeros(Kp1, 1);
            pd_sum = zeros(Kp1, 1);
            pd_count = zeros(Kp1, 1);
            detected = zeros(Kp1, 1);

            x_true = zeros(6, Kp1);
            x_est = zeros(6, Kp1);

            for m = 1:n
                tr = trials{m};
                pos_sq = pos_sq + tr.pos_sq;
                vel_sq = vel_sq + tr.vel_sq;
                es = es + tr.es;
                bcrlb_pos = bcrlb_pos + tr.bcrlb_pos;
                bcrlb_vel = bcrlb_vel + tr.bcrlb_vel;
                lambda = lambda + tr.lambda;
                b = b + tr.b;
                type_index = type_index + tr.type_index;
                action_idx = action_idx + tr.action_idx;
                pd_valid = isfinite(tr.pd);
                pd_sum(pd_valid) = pd_sum(pd_valid) + tr.pd(pd_valid);
                pd_count(pd_valid) = pd_count(pd_valid) + 1;
                detected = detected + double(tr.detected);
                x_true = x_true + tr.x_true;
                x_est = x_est + tr.x_est;
            end

            pd_mean = nan(Kp1, 1);
            has_pd = pd_count > 0;
            pd_mean(has_pd) = pd_sum(has_pd) ./ pd_count(has_pd);

            agg = struct();
            agg.time = time;
            agg.pos_rmse = sqrt(pos_sq / n);
            agg.vel_rmse = sqrt(vel_sq / n);
            agg.es = es / n;
            agg.bcrlb_pos = bcrlb_pos / n;
            agg.bcrlb_vel = bcrlb_vel / n;
            agg.lambda = lambda / n;
            agg.b = b / n;
            agg.type_index = type_index / n;
            agg.action_idx = action_idx / n;
            agg.pd = pd_mean;
            agg.detected = detected / n;
            agg.alr = 1 - mean(detected(has_pd) / n);
            agg.x_true = x_true / n;
            agg.x_est = x_est / n;
        end

        function idx = fixed_action_index(lib)
            target_lambda = 0.55e-6;
            target_b = 0;
            idx = [];
            best = inf;

            for k = 1:numel(lib)
                if strcmpi(lib(k).type, 'GPLFM')
                    score = abs(lib(k).lambda - target_lambda) / target_lambda + ...
                            abs(lib(k).b - target_b) / 1e12;
                    if score < best
                        best = score;
                        idx = k;
                    end
                end
            end

            if isempty(idx)
                idx = 1;
            end
        end

        function plot_results(results)
            fixed = results.fixed;
            t = fixed.time;
            guidance_label = upper(char(results.cfg.guidance));

            figure('Name', 'IMM-EKF trajectory');
            plot(fixed.x_true(1, :), fixed.x_true(4, :), 'k-', 'LineWidth', 1.5);
            hold on;
            plot(fixed.x_est(1, :), fixed.x_est(4, :), 'b--', 'LineWidth', 1.2);
            grid on;
            xlabel('x (m)');
            ylabel('y (m)');
            legend('Truth', 'IMM-EKF estimate', 'Location', 'best');
            title('Target trajectory');

            figure('Name', 'IMM-EKF RMSE');
            subplot(2, 1, 1);
            plot(t, fixed.pos_rmse, 'k-', 'LineWidth', 1.2);
            if isfield(results, 'adaptive')
                hold on;
                plot(t, results.adaptive.pos_rmse, 'r-', 'LineWidth', 1.2);
                legend('Fixed GPLFM', [guidance_label '-ERQL'], 'Location', 'best');
            end
            grid on;
            ylabel('Position RMSE (m)');
            title('Position tracking error');

            subplot(2, 1, 2);
            plot(t, fixed.vel_rmse, 'k-', 'LineWidth', 1.2);
            if isfield(results, 'adaptive')
                hold on;
                plot(t, results.adaptive.vel_rmse, 'r-', 'LineWidth', 1.2);
                legend('Fixed GPLFM', [guidance_label '-ERQL'], 'Location', 'best');
            end
            grid on;
            xlabel('Time (s)');
            ylabel('Velocity RMSE (m/s)');
            title('Velocity tracking error');

            figure('Name', 'IMM-EKF BCRLB');
            subplot(2, 1, 1);
            plot(t, sqrt(max(fixed.bcrlb_pos, 0)), 'k-', 'LineWidth', 1.2);
            if isfield(results, 'adaptive')
                hold on;
                plot(t, sqrt(max(results.adaptive.bcrlb_pos, 0)), ...
                    'r-', 'LineWidth', 1.2);
                legend('Fixed GPLFM', [guidance_label '-ERQL'], 'Location', 'best');
            end
            grid on;
            ylabel('BCRLB position (m)');
            title('Position BCRLB');

            subplot(2, 1, 2);
            plot(t, sqrt(max(fixed.bcrlb_vel, 0)), 'k-', 'LineWidth', 1.2);
            if isfield(results, 'adaptive')
                hold on;
                plot(t, sqrt(max(results.adaptive.bcrlb_vel, 0)), ...
                    'r-', 'LineWidth', 1.2);
                legend('Fixed GPLFM', [guidance_label '-ERQL'], 'Location', 'best');
            end
            grid on;
            xlabel('Time (s)');
            ylabel('BCRLB velocity (m/s)');
            title('Velocity BCRLB');

            figure('Name', 'IMM-EKF entropy');
            plot(t, fixed.es, 'k-', 'LineWidth', 1.2);
            if isfield(results, 'adaptive')
                hold on;
                plot(t, results.adaptive.es, 'r-', 'LineWidth', 1.2);
                legend('Fixed GPLFM', [guidance_label '-ERQL'], 'Location', 'best');
            end
            grid on;
            xlabel('Time (s)');
            ylabel('Entropy state');
            title('Estimation entropy');

            if isfield(results, 'adaptive')
                figure('Name', 'IMM-EKF waveform selection');
                types = unique({results.library.type}, 'stable');
                type_label = strjoin(arrayfun(@(k) sprintf('%d=%s', ...
                    k, types{k}), 1:numel(types), 'UniformOutput', false), ', ');
                subplot(3, 1, 1);
                stairs(t, results.adaptive.type_index, 'LineWidth', 1.2);
                grid on;
                ylabel('Waveform type');
                title(['Selected waveform type (' type_label ')']);

                subplot(3, 1, 2);
                stairs(t, results.adaptive.lambda, 'LineWidth', 1.2);
                grid on;
                ylabel('\lambda (s)');
                title('Selected pulse length');

                subplot(3, 1, 3);
                stairs(t, results.adaptive.b, 'LineWidth', 1.2);
                grid on;
                xlabel('Time (s)');
                ylabel('b (Hz/s)');
                title('Selected FM slope');
            end

            has_detection = any(isfinite(results.fixed.pd));
            if has_detection
                figure('Name', 'IMM-EKF detection');
                subplot(2, 1, 1);
                plot(t, results.fixed.pd, 'k-', 'LineWidth', 1.2);
                if isfield(results, 'adaptive')
                    hold on;
                    plot(t, results.adaptive.pd, 'r-', 'LineWidth', 1.2);
                    legend('Fixed GPLFM', [guidance_label '-ERQL'], ...
                        'Location', 'best');
                end
                grid on;
                ylabel('P_D');
                title('Detection probability');

                subplot(2, 1, 2);
                plot(t, results.fixed.detected, 'k-', 'LineWidth', 1.2);
                if isfield(results, 'adaptive')
                    hold on;
                    plot(t, results.adaptive.detected, 'r-', ...
                        'LineWidth', 1.2);
                    legend('Fixed GPLFM', [guidance_label '-ERQL'], ...
                        'Location', 'best');
                end
                grid on;
                xlabel('Time (s)');
                ylabel('Detection rate');
                title('Target detection rate');
            end
        end

        function S = symmetrize(S)
            S = (S + S') / 2;
        end

        function X = inv_spd(A)
            %INV_SPD Symmetric positive-definite inverse with jitter fallback.
            A = imm_ekf.symmetrize(A);
            n = size(A, 1);
            [~, p] = chol(A);
            if p ~= 0
                scale = max(trace(A) / n, realmin);
                A = A + 1e-12 * scale * eye(n);
                [~, p] = chol(A);
                if p ~= 0
                    A = A + 1e-10 * scale * eye(n);
                end
            end
            X = A \ eye(n);
            X = imm_ekf.symmetrize(X);
            X = imm_ekf.ensure_psd(X);
        end

        function S = ensure_psd(S)
            % Repair roundoff-level indefiniteness without changing a PSD
            % matrix.  Cholesky is the fast path; eigenvalue clipping is the
            % fallback if accumulated roundoff is larger than a small jitter.
            S = (S + S') / 2;
            [~, p] = chol(S);
            if p ~= 0
                [V, D] = eig(S);
                d = max(real(diag(D)), 0);
                S = V * diag(d) * V';
                S = (S + S') / 2;
            end
        end

        function ld = logdet(S)
            [L, p] = chol((S + S') / 2);
            if p == 0
                ld = 2 * sum(log(diag(L)));
            else
                ld = log(max(det((S + S') / 2), realmin));
            end
        end

        function a = wrap_angle(a)
            a = mod(a + pi, 2 * pi) - pi;
        end

        function s = merge_structs(defaults, user)
            s = defaults;
            if nargin < 2 || isempty(user) || ~isstruct(user)
                return;
            end

            fields = fieldnames(user);
            for k = 1:numel(fields)
                f = fields{k};
                if isfield(s, f)
                    if isstruct(s.(f)) && isstruct(user.(f))
                        s.(f) = imm_ekf.merge_structs(s.(f), user.(f));
                    elseif ~isempty(user.(f))
                        s.(f) = user.(f);
                    end
                else
                    s.(f) = user.(f);
                end
            end
        end
    end
end
