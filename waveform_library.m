function varargout = waveform_library(cmd, varargin)
%WAVEFORM_LIBRARY Waveform parameter library and measurement covariance.
%
%   lib = waveform_library(cfg)
%       Build the transmit-waveform library described in Zhu et al. (2025).
%       Each element of lib is a struct with fields:
%           type, type_index, lambda, b, name, index, I1, I2
%
%   R = waveform_library('covariance', action, cfg, range)
%       Return the 3-by-3 measurement-noise covariance for one action.
%       The measurement vector is z = [range; range_rate; azimuth].
%       action may also be a struct array; in that case R is 3-by-3-by-N.
%
%   The library contains the full five-type set:
%       GPLFM, GPHFM, GPEFM, TPCW, GPCW
%
%   GPLFM/GPCW/TPCW use the closed-form CRLBs.  GPHFM/GPEFM use the
%   numerical CRLB obtained from the Gaussian-modulated NLFM phase
%   functions of Eqs. (8), (45)-(49).  The FIM is implemented in the
%   convention that reproduces the paper's GPLFM closed form:
%
%       w(t) = 1/(lambda*sqrt(pi)) * exp(-t^2/lambda^2)
%       I1   = integral( xi'(t)^2 * w(t) )
%       I2   = integral( t * xi'(t) * w(t) )
%       J    = eta * [ 1/(2*lambda^2) + b^2*I1,  b*I2;
%                      b*I2,                     lambda^2/2 ]
%       N    = T * J^{-1} * T',   T = diag(c/2, c/(2*wc))
%
%   With xi(t) = t^2 this is exactly the GPLFM covariance of Eq. (42).
%
%   GPHFM and GPEFM phase functions are evaluated in raw seconds:
%
%       GPHFM:  xi'(t) = sign(t) / (T1 + |t|)
%       GPEFM:  xi'(t) = sign(t) * exp(|t|)
%
%   T1 is configurable through cfg.library.T1.  The default 0.1 keeps the
%   b_NLFM sweep at a chirp strength comparable to the GPLFM sweep; a much
%   smaller T1 implies a very large instantaneous bandwidth.
%
%   Reference:
%       P. Zhu, X. Si, J. Han, and J. Liang, "Nonlinear Waveform Sensing for
%       Cognitive Radar Based on Reinforcement Learning," IEEE JSTARS, 2025.

if nargin == 0
    varargout{1} = build_library(struct());
    return;
end

if isstruct(cmd)
    varargout{1} = build_library(cmd);
    return;
end

if ~ischar(cmd) && ~isstring(cmd)
    error('waveform_library:badCommand', ...
        'First input must be a cfg struct or a command string.');
end

switch lower(char(cmd))
    case 'covariance'
        if numel(varargin) < 2
            error('waveform_library:badCovarianceCall', ...
                'Usage: R = waveform_library(''covariance'', action, cfg, range).');
        end
        action = varargin{1};
        cfg = varargin{2};
        if numel(varargin) >= 3
            range = varargin{3};
        else
            range = NaN;
        end
        varargout{1} = covariance_for_action(action, cfg, range);

    case 'defaults'
        varargout{1} = library_cfg(struct());

    case 'moments'
        if numel(varargin) < 1
            error('waveform_library:badMomentsCall', ...
                'Usage: m = waveform_library(''moments'', action, cfg).');
        end
        action = varargin{1};
        cfg = varargin{2};
        lc = library_cfg(cfg);
        [I1, I2] = nl_moments(upper(char(action.type)), ...
            action.lambda, lc);
        varargout{1} = struct('I1', I1, 'I2', I2);

    otherwise
        error('waveform_library:badCommand', ...
            'Unknown command "%s". Use ''covariance'', ''defaults'', or ''moments''.', ...
            char(cmd));
end
end

% -------------------------------------------------------------------------
function lib = build_library(cfg)
lc = library_cfg(cfg);

lambda_values = lc.lambda(:).';
types = lc.types;

lib = struct('type', {}, 'type_index', {}, 'lambda', {}, ...
             'b', {}, 'name', {}, 'index', {}, 'I1', {}, 'I2', {});

index = 0;
for ti = 1:numel(types)
    type = upper(char(types{ti}));

    switch type
        case 'GPLFM'
            b_values = lc.b_GPLFM;
        case 'GPCW'
            b_values = 0;
        case 'TPCW'
            b_values = 0;
        case {'GPHFM', 'GPEFM'}
            b_values = lc.b_NLFM;
        otherwise
            error('waveform_library:badType', ...
                'Unsupported waveform type "%s".', type);
    end

    b_values = b_values(:).';
    for li = 1:numel(lambda_values)
        lambda = lambda_values(li);
        for bi = 1:numel(b_values)
            index = index + 1;
            lib(index).type = type;
            lib(index).type_index = ti;
            lib(index).lambda = lambda;
            lib(index).b = b_values(bi);
            lib(index).name = sprintf('%s_l%03d_b%03d', type, li, bi);
            lib(index).index = index;

            if strcmp(type, 'GPHFM') || strcmp(type, 'GPEFM')
                [I1, I2] = nl_moments(type, lambda, lc);
                lib(index).I1 = I1;
                lib(index).I2 = I2;
            else
                lib(index).I1 = NaN;
                lib(index).I2 = NaN;
            end
        end
    end
end

if isempty(lib)
    error('waveform_library:emptyLibrary', ...
        'The waveform library is empty. Check cfg.library.');
end
end

% -------------------------------------------------------------------------
function R = covariance_for_action(action, cfg, range)
if ~isstruct(action) || ~isfield(action, 'type') || ...
        ~isfield(action, 'lambda') || ~isfield(action, 'b')
    error('waveform_library:badAction', ...
        'action must be a struct with type, lambda, and b fields.');
end

if numel(action) > 1
    R = zeros(3, 3, numel(action));
    for k = 1:numel(action)
        R(:, :, k) = covariance_for_action(action(k), cfg, range);
    end
    return;
end

c = get_field(cfg, 'c', 299792458);
fc = get_field(cfg, 'fc', 10.4e9);
R0 = get_field(cfg, 'R0', 7000);
theta3db = get_field(cfg, 'theta3dB', 3 * pi / 180);
kappa = get_field(cfg, 'kappa', 10);
eta_floor = get_field(cfg, 'eta_floor', 1e-12);

if nargin < 3 || isempty(range) || ~isfinite(range)
    range = get_field(cfg, 'range', 10000);
end
range = max(abs(range), 1e-6);

wc = 2 * pi * fc;
lambda = action.lambda;
b = action.b;

if lambda <= 0
    error('waveform_library:badLambda', 'Pulse length lambda must be positive.');
end

% Monostatic radar equation.  eta = R0^4 / (R_Tx^2 R_Rx^2), with
% R_Tx = R_Rx = range.
eta = R0^4 / range^4;
eta = max(eta, eta_floor);

switch upper(char(action.type))
    case 'GPLFM'
        N11 = c^2 * lambda^2 / (2 * eta);
        N12 = -c^2 * b * lambda^2 / (wc * eta);
        N22 = (c^2 / (wc^2 * eta)) * ...
              (1 / (2 * lambda^2) + 2 * b^2 * lambda^2);

    case 'GPCW'
        N11 = c^2 * lambda^2 / (2 * eta);
        N12 = 0;
        N22 = c^2 / (2 * wc^2 * lambda^2 * eta);

    case 'TPCW'
        N11 = c^2 * lambda^2 / (12 * eta);
        N12 = 0;
        N22 = 5 * c^2 / (2 * wc^2 * lambda^2 * eta);

    case {'GPHFM', 'GPEFM'}
        if isfield(action, 'I1') && isfield(action, 'I2') && ...
                isfinite(action.I1) && isfinite(action.I2)
            I1 = action.I1;
            I2 = action.I2;
        else
            lc = library_cfg(cfg);
            [I1, I2] = nl_moments(upper(char(action.type)), lambda, lc);
        end

        A = 1 / (2 * lambda^2) + b^2 * I1;
        B = b * I2;
        D = lambda^2 / 2;

        % Analytic inverse of the 2-by-2 information matrix.  Writing
        % det(J)/eta^2 = A*D - B^2 = 1/4 + b^2*(I1*D - I2^2) avoids the
        % catastrophic cancellation of a direct 2-by-2 inverse when b is
        % large.  Cauchy-Schwarz guarantees I1*D - I2^2 >= 0.
        slack = max(I1 * D - I2^2, 0);
        detM = 0.25 + b^2 * slack;
        detM = max(detM, realmin);

        N11 = (c^2 / (4 * eta)) * D / detM;
        N12 = -(c^2 / (4 * wc * eta)) * B / detM;
        N22 = (c^2 / (4 * wc^2 * eta)) * A / detM;

    otherwise
        error('waveform_library:badType', ...
            'Unsupported waveform type "%s".', char(action.type));
end

sigma_theta = theta3db / (kappa * sqrt(eta));

R = [N11, N12, 0;
     N12, N22, 0;
     0,   0,   sigma_theta^2];

R = (R + R') / 2;

if any(~isfinite(R(:))) || any(diag(R) <= 0) || ...
        det(R(1:2, 1:2)) <= 0
    error('waveform_library:badCovariance', ...
        'Computed measurement covariance is not positive definite.');
end
end

% -------------------------------------------------------------------------
function [I1, I2] = nl_moments(type, lambda, lc)
%NL_MOMENTS Numerical phase-function moments for GPHFM and GPEFM.
%
%   The phase is evaluated in raw seconds.  T1 is therefore expressed in
%   seconds as well; it is configurable through cfg.library.T1.

[u, w] = gauss_hermite(max(8, round(lc.n_quad)));
t = lambda * u;

switch upper(char(type))
    case 'GPHFM'
        T1 = max(lc.T1, realmin);
        xi_prime = sign(t) ./ (T1 + abs(t));

    case 'GPEFM'
        xi_prime = sign(t) .* exp(abs(t));

    otherwise
        error('waveform_library:badType', ...
            'NLFM moments are only defined for GPHFM and GPEFM.');
end

I1 = (1 / sqrt(pi)) * sum(w .* xi_prime.^2);
I2 = (1 / sqrt(pi)) * sum(w .* t .* xi_prime);
end

% -------------------------------------------------------------------------
function [x, w] = gauss_hermite(n)
%GAUSS_HERMITE Gaussian-Hermite nodes and weights (Golub-Welsch).
persistent x_cache w_cache n_cache
if ~isempty(n_cache) && n_cache == n
    x = x_cache;
    w = w_cache;
    return;
end

k = 1:(n - 1);
beta = sqrt(k / 2);
J = diag(beta, 1) + diag(beta, -1);
[V, D] = eig(J);

[d, idx] = sort(diag(D));
V = V(:, idx);
w = sqrt(pi) * (V(1, :).').^2;
x = d;

x_cache = x;
w_cache = w;
n_cache = n;
end

% -------------------------------------------------------------------------
function lc = library_cfg(cfg)
lc = struct();

if nargin >= 1 && isstruct(cfg) && isfield(cfg, 'library') && ...
        isstruct(cfg.library) && ~isempty(cfg.library)
    lc = cfg.library;
end

if ~isfield(lc, 'lambda') || isempty(lc.lambda)
    lc.lambda = 1e-7:0.5e-7:1e-6;
end
if ~isfield(lc, 'b_GPLFM') || isempty(lc.b_GPLFM)
    lc.b_GPLFM = -1e12:0.2e12:1e12;
end
if ~isfield(lc, 'b_NLFM') || isempty(lc.b_NLFM)
    lc.b_NLFM = -1e5:0.2e5:1e5;
end
if ~isfield(lc, 'types') || isempty(lc.types)
    lc.types = {'GPLFM', 'GPHFM', 'GPEFM', 'TPCW', 'GPCW'};
elseif ischar(lc.types) || isstring(lc.types)
    lc.types = cellstr(lc.types);
end
if ~isfield(lc, 'T1') || isempty(lc.T1)
    % Raw-seconds GPHFM modulation constant.  A value of 0.1 s gives the
    % b_NLFM library a chirp strength comparable to the GPLFM library;
    % override it through cfg.library.T1.
    lc.T1 = 0.1;
end
if ~isfield(lc, 'n_quad') || isempty(lc.n_quad)
    lc.n_quad = 100;
end
end

% -------------------------------------------------------------------------
function value = get_field(s, name, default)
if isstruct(s) && isfield(s, name) && ~isempty(s.(name))
    value = s.(name);
else
    value = default;
end
end
