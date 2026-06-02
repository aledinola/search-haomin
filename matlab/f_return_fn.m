function F = f_return_fn(s,aprime,a,ell,agej,Jr,r,w,mu_n,w_r,gamma,kappa0,kappa1)
% Return function for the job-search life-cycle model.
%
% Inputs:
%   s, aprime, a, ell - scalar decision and state values supplied by VFI Toolkit.
%   agej, Jr          - scalar current age index and retirement age index.
%   remaining inputs  - scalar model parameters from Params.
%
% Output:
%   F - scalar period return; -Inf marks infeasible choices.

F = -Inf;

c = f_consumption(s,aprime,a,ell,agej,Jr,r,w,mu_n,w_r);

if c <= 0
    return
end

if gamma == 1
    utility = log(c);
else
    utility = c^(1-gamma)/(1-gamma);
end

search_cost = kappa0*s^kappa1;
F = utility - search_cost;

end %end function
