function Results = pack_job_search_results(V,Policy,PolicyVals,StationaryDist,AgeConditionalStats,AllStats,Params,a_grid,s_grid,pi_semiz,solve_time)
% Pack model solution, toolkit statistics, and requested convenience moments.
%
% Inputs:
%   V, Policy, PolicyVals, StationaryDist - VFI Toolkit solution/distribution arrays.
%   AgeConditionalStats, AllStats         - toolkit moment structs, possibly on GPU.
%   Params                                - model parameter struct.
%   a_grid, s_grid                        - asset and search grids.
%   pi_semiz                              - [n_ell,n_ell,n_s] employment transition array.
%   solve_time                            - scalar elapsed solve time in seconds.
%
% Output:
%   Results - struct with solution arrays, toolkit stats, convenience moments,
%             grids, transition probabilities, parameters, and solve time.

AgeConditionalStats = move_to_cpu(AgeConditionalStats);
AllStats = move_to_cpu(AllStats);

Moments = struct();
Moments.avg_assets_by_age = AgeConditionalStats.assets.Mean(:);
Moments.avg_employment_by_age = AgeConditionalStats.employment.Mean(:);
Moments.avg_search_by_age_non_employed = AgeConditionalStats.NonEmployedWorkingAge.search.Mean(:);
Moments.avg_assets_by_age_employment = [ ...
    AgeConditionalStats.NonEmployed.assets.Mean(:), ...
    AgeConditionalStats.Employed.assets.Mean(:)];

Results = struct();
Results.V = gather(V);
Results.Policy = gather(Policy);
Results.PolicyVals = gather(PolicyVals);
Results.StationaryDist = gather(StationaryDist);
Results.AgeConditionalStats = AgeConditionalStats;
Results.AllStats = AllStats;
Results.Moments = Moments;
Results.Params = Params;
Results.Grids.a_grid = a_grid;
Results.Grids.s_grid = s_grid;
Results.pi_semiz = pi_semiz;
Results.solve_time = solve_time;

end %end function

function out = move_to_cpu(in)
% Recursively gather gpuArray values before saving results.
%
% Input:
%   in - numeric array, gpuArray, struct, cell, or nested combination.
%
% Output:
%   out - same container shape with any gpuArray values converted to CPU arrays.

if isstruct(in)
    out = struct();
    names = fieldnames(in);
    for ii = 1:numel(names)
        out.(names{ii}) = move_to_cpu(in.(names{ii}));
    end
elseif iscell(in)
    out = cell(size(in));
    for ii = 1:numel(in)
        out{ii} = move_to_cpu(in{ii});
    end
elseif isa(in,'gpuArray')
    out = gather(in);
else
    out = in;
end

end %end function
