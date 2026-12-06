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
%   Reference:
%       P. Zhu, X. Si, J. Han, and J. Liang, "Nonlinear Waveform Sensing for
%       Cognitive Radar Based on Reinforcement Learning," IEEE JSTARS, 2025.

    properties
        cfg          % configuration struct
        models       % 1-by-3 struct array: name, F, Q, x, P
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
            end
        end

        function est = step(obj, z, R)
            %STEP Run one IMM prediction/update cycle.
            %
            %   est = f.step(z, R)
            %
            %   z : 3-by-1 measurement [range; range_rate; azimuth]
            %   R : 3-by-3 measurement covariance, or a scalar variance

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

            n = numel(obj.models);

            % ---- Model prediction probabilities and mixing weights --------
            cbar = obj.cfg.Pi' * obj.mu;          % cbar(i) = sum_j Pi(j,i) mu(j)
            cbar = max(cbar, realmin);            % Clips cbar to be a least the smallest normalized floating point number
            cbar = cbar / sum(cbar);

            mix = zeros(n, n);
            for i = 1:n
                for j = 1:n
                    % mix(j,i) is the interaction probability from model j to model i 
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

            % ---- Per-model EKF prediction and update -----------------------
            x_pred = zeros(6, n);
            P_pred = zeros(6, 6, n);
            x_upd = zeros(6, n);
            P_upd = zeros(6, 6, n);
            H_all = zeros(3, 6, n);
            S_all = zeros(3, 3, n);
            innov_all = zeros(3, n);
            loglik = zeros(n, 1);

            eye6 = eye(6);

            for i = 1:n
                F = obj.models(i).F;
                Q = obj.models(i).Q;

                x_pred(:, i) = F * x0(:, i);
                P_pred(:, :, i) = F * P0(:, :, i) * F' + Q;
                P_pred(:, :, i) = imm_ekf.symmetrize(P_pred(:, :, i));
                P_pred(:, :, i) = imm_ekf.ensure_psd(P_pred(:, :, i));

                [h, H] = imm_ekf.measurement(x_pred(:, i), obj.cfg.radar_pos);
                H_all(:, :, i) = H;

                S = H * P_pred(:, :, i) * H' + R;
                S = imm_ekf.symmetrize(S);
                S_all(:, :, i) = S;

                K = P_pred(:, :, i) * H' / S;
                
                % nu is the innovation, I.e. the difference between what would be measured given
                % 
                nu = z - h;
                nu(3) = imm_ekf.wrap_angle(nu(3));
                innov_all(:, i) = nu;

                x_upd(:, i) = x_pred(:, i) + K * nu;

                IKH = eye6 - K * H;
                % Joseph form keeps the posterior covariance symmetric/PSD. Not what is used in the paper
                %P_upd(:, :, i) = IKH * P_pred(:, :, i) * IKH' + K * R * K';

                % Usual form of KF
                P_upd(:, :, i) = IKH * P_pred(:, :, i);

                P_upd(:, :, i) = imm_ekf.symmetrize(P_upd(:, :, i));
                P_upd(:, :, i) = imm_ekf.ensure_psd(P_upd(:, :, i));


                
                loglik(i) = -0.5 * (nu' * (S \ nu) + ...
                    imm_ekf.logdet(S) + 3 * log(2 * pi));
            end

            % ---- Model probability update ---------------------------------
            logw = log(max(cbar, realmin)) + loglik;
            logw_max = max(logw);

            % If output has infinities and/or div by zeros output even distribution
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

            est = struct();
            est.x = x_fused;
            est.P = P_fused;
            est.mu = mu_new;
            est.cbar = cbar;
            est.mix = mix;
            est.x_models = x_upd;
            est.P_models = P_upd;
            est.x_pred = x_pred;
            est.P_pred = P_pred;
            est.H = H_all;
            est.S = S_all;
            est.innov = innov_all;
            est.loglik = loglik;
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
                    fprintf('  PEC-ERQL    : ARMSE pos = %.3f m, vel = %.3f m/s\n', ...
                        mean(adaptive.pos_rmse(2:end)), ...
                        mean(adaptive.vel_rmse(2:end)));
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

            models = struct('name', {}, 'F', {}, 'Q', {}, 'x', {}, 'P', {});
            models(1).name = 'CV';
            models(1).F = Fcv;
            models(1).Q = imm_ekf.ensure_psd(Qcv);
            models(2).name = 'CA';
            models(2).F = Fca;
            models(2).Q = imm_ekf.ensure_psd(Qca);
            models(3).name = 'CT';
            models(3).F = Fct;
            models(3).Q = imm_ekf.ensure_psd(Qct);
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
            es_hist(1) = control_decision.entropy(filter.P, cfg.entropy);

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

                est = filter.step(z, R);

                x_true_hist(:, k + 1) = x_true;
                x_est_hist(:, k + 1) = est.x;
                es_hist(k + 1) = control_decision.entropy(est.P, cfg.entropy);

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
            lambda = zeros(Kp1, 1);
            b = zeros(Kp1, 1);
            type_index = zeros(Kp1, 1);
            action_idx = zeros(Kp1, 1);

            x_true = zeros(6, Kp1);
            x_est = zeros(6, Kp1);

            for m = 1:n
                tr = trials{m};
                pos_sq = pos_sq + tr.pos_sq;
                vel_sq = vel_sq + tr.vel_sq;
                es = es + tr.es;
                lambda = lambda + tr.lambda;
                b = b + tr.b;
                type_index = type_index + tr.type_index;
                action_idx = action_idx + tr.action_idx;
                x_true = x_true + tr.x_true;
                x_est = x_est + tr.x_est;
            end

            agg = struct();
            agg.time = time;
            agg.pos_rmse = sqrt(pos_sq / n);
            agg.vel_rmse = sqrt(vel_sq / n);
            agg.es = es / n;
            agg.lambda = lambda / n;
            agg.b = b / n;
            agg.type_index = type_index / n;
            agg.action_idx = action_idx / n;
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
                legend('Fixed GPLFM', 'PEC-ERQL', 'Location', 'best');
            end
            grid on;
            ylabel('Position RMSE (m)');
            title('Position tracking error');

            subplot(2, 1, 2);
            plot(t, fixed.vel_rmse, 'k-', 'LineWidth', 1.2);
            if isfield(results, 'adaptive')
                hold on;
                plot(t, results.adaptive.vel_rmse, 'r-', 'LineWidth', 1.2);
                legend('Fixed GPLFM', 'PEC-ERQL', 'Location', 'best');
            end
            grid on;
            xlabel('Time (s)');
            ylabel('Velocity RMSE (m/s)');
            title('Velocity tracking error');

            figure('Name', 'IMM-EKF entropy');
            plot(t, fixed.es, 'k-', 'LineWidth', 1.2);
            if isfield(results, 'adaptive')
                hold on;
                plot(t, results.adaptive.es, 'r-', 'LineWidth', 1.2);
                legend('Fixed GPLFM', 'PEC-ERQL', 'Location', 'best');
            end
            grid on;
            xlabel('Time (s)');
            ylabel('Entropy state');
            title('Estimation entropy');

            if isfield(results, 'adaptive')
                figure('Name', 'IMM-EKF waveform selection');
                subplot(3, 1, 1);
                stairs(t, results.adaptive.type_index, 'LineWidth', 1.2);
                grid on;
                ylabel('Waveform type');
                title('Selected waveform type (1=GPLFM, 2=GPCW, 3=TPCW)');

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
        end

        function S = symmetrize(S)
            S = (S + S') / 2;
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
