classdef control_decision < handle
%CONTROL_DECISION Entropy-reward Q-learning waveform decision maker.
%
%   This controller implements the ERQL action-selection block of Zhu et al.
%   (2025).  It scores every waveform action using the model-weighted
%   predicted covariance (PEC) or the predicted Bayesian CRLB (PBCRLB) from
%   predictive_guidance, updates a Q-table with the entropy-change reward,
%   and selects the next action with zeta-greedy exploration.
%
%   Usage:
%       ctrl = control_decision(cfg, actions);
%       [idx, info] = ctrl.select(filter);
%
%   Reference:
%       Eq. (30)-(34) of Zhu et al., IEEE JSTARS, 2025.

    properties
        cfg
        actions
        Q
        last_index
        last_es
        history
    end

    methods
        function obj = control_decision(cfg, actions)
            if nargin < 1 || isempty(cfg)
                cfg = imm_ekf.default_cfg();
            end
            if nargin < 2 || isempty(actions) || ~isstruct(actions)
                error('control_decision:badActions', ...
                    'A nonempty waveform-library struct array is required.');
            end

            obj.cfg = imm_ekf.fill_cfg(cfg);
            obj.actions = actions;
            obj.Q = zeros(numel(actions), 1);
            obj.last_index = [];
            obj.last_es = [];
            obj.history = struct('ES', [], 'action', [], ...
                                 'reward', [], 'predicted_ES', []);
        end

        function [idx, info] = select(obj, filter)
            %SELECT Choose the next waveform action.
            %
            %   The previously selected action first receives the actual
            %   entropy-change reward for the newly filtered covariance.
            %   Then every candidate action receives a predicted reward based
            %   on predictive_guidance, and the Q-table is updated repeatedly
            %   for cfg.rl.n_iter iterations.

            % Use the same covariance criterion as the predictive guidance.
            % Mixing det(P) here with a predicted det(C) would make the
            % entropy-change reward inconsistent for PBCRLB.
            if strcmpi(obj.cfg.guidance, 'PBCRLB')
                ES_now = control_decision.entropy( ...
                    filter.bcrlb(), obj.cfg.entropy);
            else
                ES_now = control_decision.entropy( ...
                    filter.P, obj.cfg.entropy);
            end

            alpha = obj.cfg.rl.alpha;
            gamma = obj.cfg.rl.gamma;
            zeta = obj.cfg.rl.zeta;
            n_iter = max(0, round(obj.cfg.rl.n_iter));

            actual_reward = NaN;
            if ~isempty(obj.last_index) && ~isempty(obj.last_es)
                actual_reward = control_decision.reward(obj.last_es, ES_now);
                qmax = max(obj.Q);
                obj.Q(obj.last_index) = obj.Q(obj.last_index) + ...
                    alpha * (actual_reward + gamma * qmax - ...
                             obj.Q(obj.last_index));
            end

            pred = predictive_guidance(filter, obj.actions, obj.cfg, ...
                obj.cfg.guidance);

            predicted_reward = control_decision.reward(ES_now, pred.ES);

            for it = 1:n_iter
                qmax = max(obj.Q);
                obj.Q = obj.Q + alpha * ...
                    (predicted_reward + gamma * qmax - obj.Q);
            end

            explored = rand() < zeta;
            if explored
                idx = randi(numel(obj.actions));
            else
                qmax = max(obj.Q);
                candidates = find(obj.Q >= qmax - 1e-12);
                if isempty(candidates)
                    [~, idx] = max(obj.Q);
                else
                    idx = candidates(randi(numel(candidates)));
                end
            end

            info = struct();
            info.ES_now = ES_now;
            info.predicted_ES = pred.ES;
            info.predicted_reward = predicted_reward;
            info.actual_reward = actual_reward;
            info.Q = obj.Q;
            info.action_index = idx;
            info.explored = explored;

            obj.history.ES(end + 1, 1) = ES_now;
            obj.history.action(end + 1, 1) = idx;
            obj.history.reward(end + 1, 1) = actual_reward;
            obj.history.predicted_ES(end + 1, 1) = pred.ES(idx);

            obj.last_index = idx;
            obj.last_es = ES_now;
        end
    end

    methods (Static)
        function ES = entropy(P, mode)
            %ENTROPY Entropic state metric used by the reward function.
            if nargin < 2 || isempty(mode)
                mode = 'det';
            end

            P = (P + P') / 2;

            switch lower(char(mode))
                case 'det'
                    ES = det(P);
                    if ~isfinite(ES) || ES < 0
                        ES = 0;
                    end

                case 'logdet'
                    ES = log(max(det(P), realmin));
                    if ~isfinite(ES)
                        ES = 0;
                    end

                case 'trace'
                    ES = trace(P);
                    if ~isfinite(ES) || ES < 0
                        ES = 0;
                    end

                otherwise
                    error('control_decision:badEntropy', ...
                        'Unknown entropy mode "%s".', char(mode));
            end
        end

        function r = reward(es_prev, es_now)
            %REWARD Entropy-change reward from Eq. (34).
            d = es_prev - es_now;
            r = zeros(size(d));
            changed = (d ~= 0);
            r(changed) = log(1 + abs(d(changed))) .* sign(d(changed));
        end
    end
end
