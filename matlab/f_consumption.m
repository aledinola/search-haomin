function c = f_consumption(s,aprime,a,ell,agej,Jr,r,w,mu_n,w_r)
% Return function for the job-search life-cycle model.
%
% Inputs:
%   s, aprime, a, ell - scalar decision and state values supplied by VFI Toolkit.
%   agej, Jr          - scalar current age index and retirement age index.
%   remaining inputs  - scalar model parameters from Params.
%
% Output:
%   c - consumption, scalar

if agej < Jr
    c = (1+r)*a + w*(ell == 1) + mu_n*w*(ell == 0) - aprime;
else
    c = (1+r)*a + w_r - aprime;
end

end %end function
