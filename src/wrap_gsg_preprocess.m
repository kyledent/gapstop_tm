function [p,o,s,f] = wrap_gsg_preprocess(rootdir,param_name,n_cores,call_from_python,random_seed)
%% wrap gsg_preprocess with save output to mat
%% this is a temporary solution unit preprocessing is available from python

[p, o, s, f] = gsg_preprocess(rootdir, param_name, n_cores, random_seed);

if call_from_python
    %% o.wedgelist:
    %% array of structures to structure of arrays (since Matlab's internal
    %% handling of the former is not exposed to python
    wf = fields(o.wedgelist(1));
    for i=1:length(wf)
        o.tmp.(wf{i}) = {o.wedgelist.(wf{i})};
    end
    o.wedgelist = o.tmp;
end
