function [is_same, rmse] = compute_rmse(d1,d2,allowed_eps)

d1=d1(:);
d2=d2(:);

if(nargin==3)
    eps=allowed_eps;
else
    eps=0;
end


rmse = sqrt(mean((d1 - d2).^2));

if(rmse<=eps)
    is_same=true;
else
    is_same=false;
end