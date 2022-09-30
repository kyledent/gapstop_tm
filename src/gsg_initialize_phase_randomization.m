function o = gsg_initialize_phase_randomization(p,o,s)
%% randomize_phases_under_bpf
% Generate noise volumes by randomizing the phases under the areas passed
% through by the bandpass filter.
%
% WW 09-2018

%% Check check


% Check for override setting
if gsg_check_param(p,'noise_corr')
    o.noise_corr = p.noise_corr;    
else 
    o.noise_corr = false;
end

% Return if no noise-correlation needed
if ~o.noise_corr
    return
end


%% Randomize phases for each map
disp([s.nn,'Initialize parameters for phase-randomization...']);


% Find pass-through indices
o.pt_idx = find(o.tmpl_bpf);
o.n_pt_pix = numel(o.pt_idx);

% Initialize cell for each template
o.pr_tmpl = cell(1,1);

% Calculate phase-randomized volues
disp([s.nn,'Generating phase-randomized volumes...']);

    
% Split amplitudes and phases
ft = fftn(o.tmpl{1});
amp = abs(ft(o.pt_idx));
phase = exp(1i.*angle(ft(o.pt_idx)));
clear ft

% Initialize cell
o.pr_tmpl{1} = cell(o.noise_corr,1);

for j = 1:o.noise_corr

    % Generate randomized indices
    rng(round(o.rseed/(1*j)),'twister');    
    r_idx = o.pt_idx(randperm(o.n_pt_pix));

    % Generate randomized map
    ftTmpl = zeros(o.tmpl_size,o.tmpl_size,o.tmpl_size,'single');
    ftTmpl(r_idx) = amp.*phase;
    o.pr_tmpl{1}{j} = real(ifftn(ftTmpl));

end
        
        


