function pi_semiz = build_job_search_pi_semiz(n_ell,s_grid,lambda_bar,delta)
% Build pi(ell,ellprime|s) for ell=0 non-employed and ell=1 employed.
%
% Inputs:
%   n_ell      - scalar number of employment states.
%   s_grid     - [n_s,1] search-effort grid.
%   lambda_bar - scalar baseline job-finding parameter.
%   delta      - scalar separation probability.
%
% Output:
%   pi_semiz - [n_ell,n_ell,n_s] transition matrix over ell conditional on s.

n_s = numel(s_grid);
pi_semiz = zeros(n_ell,n_ell,n_s);

for s_c = 1:n_s
    lambda_s = min(1,s_grid(s_c)*lambda_bar);

    pi_semiz(1,1,s_c) = 1 - lambda_s;
    pi_semiz(1,2,s_c) = lambda_s;
    pi_semiz(2,1,s_c) = delta;
    pi_semiz(2,2,s_c) = 1 - delta;
end

end %end function
