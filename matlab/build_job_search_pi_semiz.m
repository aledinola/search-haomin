function pi_semiz = build_job_search_pi_semiz(n_ell,s_grid,lambda_bar,delta,J,Jr)
% Build pi(ell,ellprime|s) for ell=0 non-employed and ell=1 employed.
%
% Inputs:
%   n_ell      - scalar number of employment states.
%   s_grid     - [n_s,1] search-effort grid.
%   lambda_bar - scalar baseline job-finding parameter.
%   delta      - scalar separation probability.
%   J, Jr      - scalar final age and retirement age indexes.
%
% Output:
%   pi_semiz - [n_ell,n_ell,n_s,J] transition matrix over ell conditional on s and age.

n_s      = numel(s_grid);
pi_semiz = zeros(n_ell,n_ell,n_s,J);

for j_c=1:J
    for s_c = 1:n_s
        if j_c<Jr
            % Working age
            lambda_s = min(1,s_grid(s_c)*lambda_bar);
            pi_semiz(:,:,s_c,j_c) = [1-lambda_s, lambda_s;
                                    delta,     1-delta];
        else
            % Retired
            pi_semiz(:,:,s_c,j_c) = [1,0;
                                     1,0];
        end
    end %end s
end %end age

end %end function
