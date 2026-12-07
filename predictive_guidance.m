function pred = predictive_guidance(filter, actions, cfg, method)
%PREDICTIVE_GUIDANCE One-step model-weighted covariance prediction.
%
%   pred = predictive_guidance(filter, actions, cfg)
%   pred = predictive_guidance(filter, actions, cfg, 'PEC')
%   pred = predictive_guidance(filter, actions, cfg, 'PBCRLB')
%
%   For every candidate waveform action this function propagates each IMM
%   model by one step and fuses the resulting covariances with the current
%   model probabilities.  Two criteria are supported:
%
%       'PEC'    : expected posterior covariance from the Riccati update.
%       'PBCRLB' : predicted Bayesian Cramer-Rao lower bound, obtained from
%                  the per-model Bayesian information matrix (BIM).  The
%                  prediction is J_P = (Q + F J^{-1} F')^{-1} and the data
%                  contribution is J_Z = H' R^{-1} H.
%
%   Inputs:
%       filter  : imm_ekf object
%       actions : waveform struct array from waveform_library
%       cfg     : configuration struct (defaults to filter.cfg)
%       method  : 'PEC' or 'PBCRLB' (defaults to cfg.guidance)
%
%   Output pred fields:
%       ES      : N-by-1 determinant entropy metric det(C)
%       trace   : N-by-1 trace of the predicted covariance
%       P       : 6-by-6-by-N predicted covariances
%       C_models: 6-by-6-by-n_models-by-N per-model BCRLBs (PBCRLB only)
%       method  : criterion name
%       entropy_mode : 'det', 'logdet', or 'trace'
%
%   Reference:
%       Eq. (14)-(17), (30)-(34) and the PBCRLB recursion of Zhu et al.,
%       IEEE JSTARS, 2025.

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

if ~any(strcmp(method, {'PEC', 'PBCRLB'}))
    error('predictive_guidance:badMethod', ...
        'Unknown guidance method "%s".', method);
end

n_actions = numel(actions);
n_models = numel(filter.models);
eye6 = eye(6);

% ---- Per-model quantities that do not depend on the waveform -------------
x_pred = zeros(6, n_models);
P_pred = zeros(6, 6, n_models);
H_all = zeros(3, 6, n_models);
r_pred = zeros(n_models, 1);
J_pred_bim = zeros(6, 6, n_models);

for i = 1:n_models
    F = filter.models(i).F;
    Q = filter.models(i).Q;
    x_i = filter.models(i).x;
    P_i = filter.models(i).P;

    x_pred(:, i) = F * x_i;
    P_pred(:, :, i) = F * P_i * F' + Q;
    P_pred(:, :, i) = (P_pred(:, :, i) + P_pred(:, :, i)') / 2;
    P_pred(:, :, i) = ensure_psd_local(P_pred(:, :, i));

    [~, H_all(:, :, i)] = imm_ekf.measurement( ...
        x_pred(:, i), filter.cfg.radar_pos);
    r_pred(i) = norm(x_pred([1, 4], i) - filter.cfg.radar_pos);

    if strcmp(method, 'PBCRLB')
        if isfield(filter.models(i), 'J') && ~isempty(filter.models(i).J)
            J_prev = filter.models(i).J;
        else
            J_prev = inv_spd_local(P_i);
        end
        C_prev = inv_spd_local(J_prev);
        J_pred_bim(:, :, i) = inv_spd_local(Q + F * C_prev * F');
        J_pred_bim(:, :, i) = symmetrize_local(J_pred_bim(:, :, i));
        J_pred_bim(:, :, i) = ensure_psd_local(J_pred_bim(:, :, i));
    end
end

% ---- Per-action measurement covariances ----------------------------------
% Batch the covariance evaluation per model: it depends on the action but
% not on the state-update arithmetic below.
R_all = zeros(3, 3, n_models, n_actions);
for i = 1:n_models
    R_all(:, :, i, :) = waveform_library('covariance', actions, cfg, r_pred(i));
end

% ---- Per-action covariance prediction ------------------------------------
P_all = zeros(6, 6, n_actions);
C_models_all = zeros(6, 6, n_models, n_actions);
ES = zeros(n_actions, 1);
TR = zeros(n_actions, 1);

for a = 1:n_actions
    P_weighted = zeros(6, 6);

    for i = 1:n_models
        H = H_all(:, :, i);
        R = R_all(:, :, i, a);
        R = symmetrize_local(R);

        switch method
            case 'PEC'
                P_p = P_pred(:, :, i);
                S = H * P_p * H' + R;
                S = symmetrize_local(S);
                K = P_p * H' / S;

                IKH = eye6 - K * H;
                P_post = IKH * P_p * IKH' + K * R * K';
                P_post = symmetrize_local(P_post);
                P_post = ensure_psd_local(P_post);

            case 'PBCRLB'
                R_inv = R \ eye(3);
                J_i = J_pred_bim(:, :, i) + H' * (R_inv * H);
                J_i = symmetrize_local(J_i);
                J_i = ensure_psd_local(J_i);
                P_post = inv_spd_local(J_i);
                C_models_all(:, :, i, a) = P_post;
        end

        P_weighted = P_weighted + filter.mu(i) * P_post;
    end

    P_weighted = symmetrize_local(P_weighted);
    P_weighted = ensure_psd_local(P_weighted);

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
if strcmp(method, 'PBCRLB')
    pred.C_models = C_models_all;
else
    pred.C_models = [];
end
pred.method = method;
pred.entropy_mode = entropy_mode;
pred.actions = actions;
end

% -------------------------------------------------------------------------
function S = symmetrize_local(S)
S = (S + S') / 2;
end

function X = inv_spd_local(A)
A = symmetrize_local(A);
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
X = symmetrize_local(X);
X = ensure_psd_local(X);
end

function S = ensure_psd_local(S)
S = symmetrize_local(S);
[~, p] = chol(S);
if p ~= 0
    [V, D] = eig(S);
    d = max(real(diag(D)), 0);
    S = V * diag(d) * V';
    S = symmetrize_local(S);
end
end
