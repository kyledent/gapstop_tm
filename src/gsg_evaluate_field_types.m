function s = gsg_evaluate_field_types(s, field_types)
%% BT: maybe not necessary - if starfile is read to pandaframes this comes for free
%% evaulte_field_types
% A function for evaluating the types of fields within a struct array. 
%
% WW 05-2018

%% Evaluate

% Get struct fields
fields = fieldnames(s);
n_fields = numel(fields);


% Evaluate fields
for i = 1:n_fields
    
    idx = strcmp(fields{i},field_types(:,1));
    
    if all(idx==false)
    
        warning(['ACHTUNG!!! Input struct has extra field "',fields{i},'"!!! Extra field removed!!!']);
        s = rmfield(s,fields{i});
        
    else
        t=field_types{idx,2};
        switch t
            case 'num' 
                numcell = cellfun(@(x) str2double(x), {s.(fields{i})},'UniformOutput', false);
                [s.(fields{i})] = numcell{:};

            case 'boo'
                boocell = num2cell(cellfun(@(x) gsg_eval_bool(x),{s.(fields{i})}));
                [s.(fields{i})] = boocell{:};
        end
    end
end





