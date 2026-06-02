function StationaryDist = compute_job_search_distribution(jequaloneDist,Policy,pol_aprime,AgeWeights,n_d,n_a,n_semiz,N_j,a_grid,pi_semiz)
% Compute the finite-horizon distribution for the job-search model.
%
% Inputs:
%   jequaloneDist - [n_a,n_semiz] initial age-1 distribution.
%   Policy        - VFI Toolkit policy index array.
%   pol_aprime    - [n_a,n_semiz,N_j] next-period asset policy values.
%   AgeWeights    - [1,N_j] or [N_j,1] age weights used by the toolkit.
%   n_d           - scalar number of search choices.
%   n_a           - scalar number of asset grid points.
%   n_semiz       - scalar number of employment states.
%   N_j           - scalar number of ages.
%   a_grid        - [n_a,1] asset grid.
%   pi_semiz      - [n_semiz,n_semiz,n_d,N_j] transition probabilities.
%
% Output:
%   StationaryDist - [n_a,n_semiz,N_j] age-weighted distribution.

Policy        = gather(Policy);
pol_aprime    = gather(pol_aprime);
jequaloneDist = gather(jequaloneDist);
a_grid        = gather(a_grid(:));
pi_semiz      = gather(pi_semiz);
AgeWeights    = gather(AgeWeights(:)');

if abs(sum(jequaloneDist(:))-1) > 1e-9
    error('Initial distribution must have mass one.')
end
if numel(AgeWeights) ~= N_j
    error('AgeWeights must have one entry for each age.')
end
if abs(sum(AgeWeights)-1) > 1e-12
    error('AgeWeights must sum to one.')
end

Policy = reshape(Policy,[size(Policy,1),n_a,n_semiz,N_j]);
pol_aprime = reshape(pol_aprime,[n_a,n_semiz,N_j]);

StationaryDist_unweighted = zeros(n_a,n_semiz,N_j);
StationaryDist_unweighted(:,:,1) = jequaloneDist;

for j_c = 1:(N_j-1)
    for a_c = 1:n_a
        for ell_c = 1:n_semiz
            mass = StationaryDist_unweighted(a_c,ell_c,j_c);
            if mass == 0
                continue
            end

            s_idx = Policy(1,a_c,ell_c,j_c);
            aprime = pol_aprime(a_c,ell_c,j_c);
            [aprime_idx,aprime_prob] = asset_lottery(aprime,a_grid);

            for ellprime_c = 1:n_semiz
                ell_prob = pi_semiz(ell_c,ellprime_c,s_idx,j_c);
                for a_lottery_c = 1:numel(aprime_idx)
                    StationaryDist_unweighted(aprime_idx(a_lottery_c),ellprime_c,j_c+1) = ...
                        StationaryDist_unweighted(aprime_idx(a_lottery_c),ellprime_c,j_c+1) + ...
                        mass*ell_prob*aprime_prob(a_lottery_c);
                end
            end
        end
    end
end

StationaryDist = StationaryDist_unweighted.*reshape(AgeWeights,[1,1,N_j]);

end %end function

function [aprime_idx,aprime_prob] = asset_lottery(aprime,a_grid)
% Return asset-grid lottery destinations and probabilities for aprime.
%
% Inputs:
%   aprime - scalar next-period asset value.
%   a_grid - [n_a,1] asset grid.
%
% Output:
%   aprime_idx  - [1,1] or [1,2] destination asset indexes.
%   aprime_prob - matching probabilities for each destination.

n_a = numel(a_grid);
tol = 1e-12;

if aprime <= a_grid(1) + tol
    aprime_idx = 1;
    aprime_prob = 1;
    return
end

if aprime >= a_grid(end) - tol
    aprime_idx = n_a;
    aprime_prob = 1;
    return
end

aprime_lower_idx = find(a_grid <= aprime + tol,1,'last');
aprime_upper_idx = aprime_lower_idx + 1;

prob_upper = (aprime - a_grid(aprime_lower_idx))/(a_grid(aprime_upper_idx)-a_grid(aprime_lower_idx));
prob_upper = min(max(prob_upper,0),1);
prob_lower = 1 - prob_upper;

if prob_upper <= tol
    aprime_idx = aprime_lower_idx;
    aprime_prob = 1;
elseif prob_lower <= tol
    aprime_idx = aprime_upper_idx;
    aprime_prob = 1;
else
    aprime_idx = [aprime_lower_idx,aprime_upper_idx];
    aprime_prob = [prob_lower,prob_upper];
end

end %end function
