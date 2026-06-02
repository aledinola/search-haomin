%% Job-search life-cycle model with VFI Toolkit
% Implements documentation/model.tex.

%% 1. Preliminaries
clear,clc,close all

thisFolder = fileparts(mfilename('fullpath'));
toolkitPath = fullfile(thisFolder,'..','..','VFIToolkit-matlab');

addpath(genpath(toolkitPath));
addpath(thisFolder);

%% 2. Parameters, grids, options, and transition probabilities
Params     = struct();
vfoptions  = struct();
simoptions = struct();

% Demographics
Params.J    = 45;         % number of life-cycle periods
Params.Jr   = 31;         % retirement age index (first age in retirement)
N_j         = Params.J;   % finite-horizon length
Params.agej = 1:Params.J; % age grid

% Preferences
Params.beta   = 0.965;  % discount factor
Params.gamma  = 3.0;   % coefficient of relative risk aversion
Params.kappa0 = 1.2;  % search cost scale
Params.kappa1 = 1.5;   % search cost curvature

% Prices and transfers
Params.r    = 0.03;    % interest rate
Params.w    = 1.0;     % wage
Params.mu_n = 0.40;    % non-employment replacement rate
Params.w_r  = 0.45;    % pension benefit

% Employment transition parameters and initial distribution
Params.lambda_bar = 0.5; % baseline job-finding rate
Params.delta      = 0.05; % job separation rate
Params.initial_employment_prob = 0.80; % initial employed share

% Numerical parameters
Params.n_a   = 600;     % number of asset grid points
Params.a_min = 0.0;     % minimum asset grid value
Params.a_max = 15.0;    % maximum asset grid value

s_min = 0;
s_max = 2;
%s_grid = linspace(s_min,s_max,20)';
s_grid = [0;0.4;0.8;1.2;1.6;2.0]; % search effort grid (Wang RED paper)
%s_grid = 1.2;
s_grid = s_grid(:);
n_d    = numel(s_grid);           % number of discrete choices
d_grid = s_grid;                  % VFI Toolkit decision grid

n_a = Params.n_a;                 % asset grid size passed to toolkit
a_grid = Params.a_max*(linspace(0,1,n_a)'.^3); % asset grid

% No standard exogenous Markov state in the baseline model.
n_z    = 0;  % number of exogenous Markov states
z_grid = []; % exogenous Markov state grid
pi_z   = []; % exogenous Markov transition matrix

% Semi-exogenous state: ell=0 non-employed, ell=1 employed.
n_ell    = 2;     % number of employment states
n_semiz  = n_ell; % number of semi-exogenous states
ell_grid = [0;1]; % employment state grid (0=non-empl,1=empl)
% employment transition array (ell,ell'|s,j)
pi_semiz = build_job_search_pi_semiz(n_ell,s_grid,Params.lambda_bar,Params.delta,Params.J,Params.Jr);

if ~isequal(size(pi_semiz),[n_ell,n_ell,n_d,N_j])
    error('pi_semiz has the wrong size.')
end
if any(pi_semiz(:)<0)
    error('pi_semiz contains negative probabilities.')
end
if max(abs(sum(pi_semiz,2)-1),[],'all') >= 1e-12
    error('Rows of pi_semiz must sum to one.')
end

% Toolkit options for VFI and distribution/simulation commands
vfoptions.verbose          = 1;
vfoptions.divideandconquer = 0;
vfoptions.gridinterplayer  = 1;  % interpolate aprime between asset-grid points
vfoptions.ngridinterp      = 20; % points between consecutive asset-grid points
vfoptions.n_semiz    = n_semiz;
vfoptions.semiz_grid = ell_grid;
vfoptions.l_dsemiz   = 1;
vfoptions.pi_semiz   = pi_semiz;

simoptions.n_semiz    = vfoptions.n_semiz;
simoptions.semiz_grid = vfoptions.semiz_grid;
simoptions.l_dsemiz   = vfoptions.l_dsemiz;
simoptions.pi_semiz   = pi_semiz;
simoptions.d_grid     = d_grid;
simoptions.gridinterplayer = vfoptions.gridinterplayer;
simoptions.ngridinterp = vfoptions.ngridinterp;
simoptions.npoints    = 50;
simoptions.nquantiles = 10;
simoptions.whichstats = [1,1,1,0,0,0,0];

DiscountFactorParamNames = {'beta'};

ReturnFn = @(s,aprime,a,ell,agej,Jr,r,w,mu_n,w_r,gamma,kappa0,kappa1) ...
    f_return_fn(s,aprime,a,ell,agej,Jr,r,w,mu_n,w_r,gamma,kappa0,kappa1);

%% 3. Value function iteration for finite horizon
disp('Solving value function and policy function with VFI Toolkit...')
t_start = tic;
[V,Policy] = ValueFnIter_Case1_FHorz(n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,pi_z,ReturnFn,Params,DiscountFactorParamNames,[],vfoptions);
solve_time = toc(t_start);
fprintf('Value function iteration completed in %6.2f seconds.\n',solve_time);

PolicyVals = PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,simoptions);
pol_aprime = squeeze(PolicyVals(2,:,:,:)); % (a,ell,age)
pol_search = squeeze(PolicyVals(1,:,:,:)); % (a,ell,age)

figure,plot(a_grid,a_grid,'--',a_grid,pol_aprime(:,:,1))
title('Nest period assets policy function')
legend('Non-employed, age=1','Employed, age=1')

figure,plot(a_grid,pol_search(:,:,20))
title('Nest period assets policy function')
legend('Non-employed, age=20','Employed, age=20')

%% 4. Distribution for finite horizon
jequaloneDist = zeros(n_a,n_semiz,'gpuArray');
jequaloneDist(1,1) = 1 - Params.initial_employment_prob;
jequaloneDist(1,n_ell) = Params.initial_employment_prob;

Params.mewj = ones(1,N_j);
Params.mewj = Params.mewj./sum(Params.mewj);
AgeWeightsParamNames = {'mewj'};

disp('Computing finite-horizon distribution...')
% StationaryDist (a,ell,age)
StationaryDist = StationaryDist_FHorz_Case1(jequaloneDist,AgeWeightsParamNames,Policy,n_d,n_a,n_z,N_j,pi_z,Params,simoptions);

StationaryDist_check = compute_job_search_distribution(jequaloneDist,Policy,pol_aprime,Params.mewj,n_d,n_a,n_semiz,N_j,a_grid,pi_semiz);
max_stationary_dist_diff = max(abs(gather(StationaryDist(:))-StationaryDist_check(:)));
if max_stationary_dist_diff > 1e-10
    error('Custom distribution differs from StationaryDist_FHorz_Case1 by %g.',max_stationary_dist_diff)
end
fprintf('Custom distribution check passed. Max absolute difference: %.3e.\n',max_stationary_dist_diff);

StationaryDist_a = sum(StationaryDist,[2,3]);
figure,plot(a_grid,StationaryDist_a)
title('Marginal distribution of assets')

%% 5. Calculation of model moments
FnsToEvaluate        = struct();
FnsToEvaluate.assets = @(s,aprime,a,ell) a;
FnsToEvaluate.aprime = @(s,aprime,a,ell) aprime;
FnsToEvaluate.search = @(s,aprime,a,ell) s;
FnsToEvaluate.employment = @(s,aprime,a,ell) (ell==1);
FnsToEvaluate.consumption = @(s,aprime,a,ell,agej,Jr,r,w,mu_n,w_r)...
    f_consumption(s,aprime,a,ell,agej,Jr,r,w,mu_n,w_r);

simoptions_more = simoptions;
simoptions_more.agegroupings = 1:1:N_j;
simoptions_more.conditionalrestrictions.NonEmployed = @(s,aprime,a,ell) (ell==0);
simoptions_more.conditionalrestrictions.Employed = @(s,aprime,a,ell) (ell==1);
simoptions_more.conditionalrestrictions.NonEmployedWorkingAge = @(s,aprime,a,ell,agej,Jr) ((ell==0).*(agej<Jr));

disp('Computing age profiles with VFI Toolkit...')
t_start = tic;
AgeCondStats = LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions_more);
solve_time = toc(t_start);
fprintf('AgeConditionalStats completed in %6.2f seconds.\n',solve_time);

avg_consumption_by_age = gather(AgeCondStats.consumption.Mean(:));
avg_assets_by_age = gather(AgeCondStats.assets.Mean(:));
avg_aprime_by_age = gather(AgeCondStats.aprime.Mean(:));
avg_employment_by_age = gather(AgeCondStats.employment.Mean(:));
avg_search_by_age_non_employed = gather(AgeCondStats.NonEmployedWorkingAge.search.Mean(:));
avg_assets_by_age_employment = gather([AgeCondStats.NonEmployed.assets.Mean(:),...
                                      AgeCondStats.Employed.assets.Mean(:)]);
avg_aprime_by_age_employment = gather([AgeCondStats.NonEmployed.aprime.Mean(:), ...
                                       AgeCondStats.Employed.aprime.Mean(:)]);

age_grid = Params.agej(:);

figure;
plot(age_grid,avg_assets_by_age,'LineWidth',1.5)
xlabel('Age')
ylabel('Assets')
title('Average Assets by Age')
grid on

figure;
plot(age_grid,avg_aprime_by_age,'LineWidth',1.5)
xlabel('Age')
ylabel('Assets')
title('Average aprime by Age')
grid on

figure;
plot(age_grid,avg_consumption_by_age,'LineWidth',1.5)
xlabel('Age')
ylabel('Assets')
title('Average consumption by Age')
grid on

% Current assets are inherited from the previous period; aprime shows how
% current employment status changes the saving decision at a given age.
figure;
plot(age_grid(1:Params.Jr-1),avg_assets_by_age_employment(1:Params.Jr-1,1),'LineWidth',1.5)
hold on
plot(age_grid(1:Params.Jr-1),avg_assets_by_age_employment(1:Params.Jr-1,2),'LineWidth',1.5)
hold off
xlabel('Age')
ylabel('Assets')
title('Average Current Assets by Age and Employment Status')
legend('Non-employed','Employed','Location','best')
grid on

figure;
plot(age_grid(1:Params.Jr-1),avg_aprime_by_age_employment(1:Params.Jr-1,1),'LineWidth',1.5)
hold on
plot(age_grid(1:Params.Jr-1),avg_aprime_by_age_employment(1:Params.Jr-1,2),'LineWidth',1.5)
hold off
xlabel('Age')
ylabel('Next-period assets')
title('Average Next-Period Assets by Age and Employment Status')
legend('Non-employed','Employed','Location','best')
grid on

figure;
plot(age_grid,avg_search_by_age_non_employed,'LineWidth',1.5)
xlabel('Age')
ylabel('Search effort')
title('Average Search Effort by Age, Non-employed Working-age Agents')
grid on

figure;
plot(age_grid,avg_employment_by_age,'LineWidth',1.5)
xlabel('Age')
ylabel('Employment rate')
title('Average Employment by Age')
ylim([0,1])
grid on
