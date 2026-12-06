function pred = predictive_guidance(filter, actions, cfg, method)
%PREDICTIVE_GUIDANCE One-step model-weighted covariance prediction.
%
%   pred = predictive_guidance(filter, actions, cfg)
%   pred = predictive_guidance(filter, actions, cfg, 'PEC')
%
%   For every candidate waveform action, this function propagates each IMM
%   model by one step using the Riccati equation, applies the hypothetical
%   measurement update with that action's covariance R(theta), and fuses the
%   resulting covariances with the current model probabilities.  The result
%   is the expected posterior covariance (PEC) used by the ERQL controller.
%
%   Inputs:
%       filter  : imm_ekf object
%       actions : waveform struct array from waveform_library
%       cfg     : configuration struct (defaults to filter.cfg)
%       method  : 'PEC' (implemented) or 'PBCRLB' (phase 2)
%
%   Output pred fields:
%       ES      : N-by-1 determinant entropy metric det(P)
%       trace   : N-by-1 trace of the predicted covariance
%       P       : 6-by-6-by-N predicted covariances
%       method  : criterion name
%       entropy_mode : 'det', 'logdet', or 'trace'
%
%   Reference:
%       Eq. (14)-(17) and Eq. (32) of Zhu et al., IEEE JSTARS, 2025.

if nargin < 3 || isempty(cfg)
    cfg = filter.cfg;
end

if ischar(cfg) || isstring(cfg)
    method = char(cfg);
    cfg = filter.cfg;
end

if nargin < 4 || isempty(method)
    if isfield(cfg, 'guidance') && ~isempty(cfg.guidance)
        method = cfg.guidance;
    else
        method = 'PEC';
    end
end
method = upper(char(method));

entropy_mode = 'det';
if isfield(cfg, 'entropy') && ~isempty(cfg.entropy)
    entropy_mode = lower(char(cfg.entropy));
end

if ~isstruct(actions) || isempty(actions) || ...
        ~isfield(actions, 'type') || ~isfield(actions, 'lambda') || ...
        ~isfield(actions, 'b')
    error('predictive_guidance:badActions', ...
        'actions must be a nonempty waveform-library struct array.');
end

n_actions = numel(actions);
n_models = numel(filter.models);
eye6 = eye(6);

P_all = zeros(6, 6, n_actions);
ES = zeros(n_actions, 1);
TR = zeros(n_actions, 1);

for a = 1:n_actions
    P_weighted = zeros(6, 6);

    for i = 1:n_models
        F = filter.models(i).F;
        Q = filter.models(i).Q;
        x_i = filter.models(i).x;
        P_i = filter.models(i).P;

        % Riccati prediction for this model.
        x_pred = F * x_i;
        P_pred = F * P_i * F' + Q;
        P_pred = (P_pred + P_pred') / 2;

        [~, H] = imm_ekf.measurement(x_pred, filter.cfg.radar_pos);
        r_pred = norm(x_pred([1, 4]) - filter.cfg.radar_pos);
        R = waveform_library('covariance', actions(a), cfg, r_pred);

        switch method
            case 'PEC'
                S = H * P_pred * H' + R;
                S = (S + S') / 2;
                K = P_pred * H' / S;

                IKH = eye6 - K * H;
                P_post = IKH * P_pred * IKH' + K * R * K';
                P_post = (P_post + P_post') / 2;

            case 'PBCRLB'
                error('predictive_guidance:notImplemented', ...
                    ['PBCRLB is scheduled for phase 2. ' ...
                     'Use method = ''PEC'' for now.']);

            otherwise
                error('predictive_guidance:badMethod', ...
                    'Unknown guidance method "%s".', method);
        end

        P_weighted = P_weighted + filter.mu(i) * P_post;
    end

    P_weighted = (P_weighted + P_weighted') / 2;

    P_all(:, :, a) = P_weighted;
    switch entropy_mode
        case 'det'
            ES(a) = max(det(P_weighted), 0);
        case 'logdet'
            ES(a) = log(max(det(P_weighted), realmin));
        case 'trace'
            ES(a) = trace(P_weighted);
        otherwise
            error('predictive_guidance:badEntropy', ...
                'Unknown entropy mode "%s".', entropy_mode);
    end
    TR(a) = trace(P_weighted);
end

pred = struct();
pred.ES = ES;
pred.trace = TR;
pred.P = P_all;
pred.method = method;
pred.entropy_mode = entropy_mode;
pred.actions = actions;
end
