function [best_sg, tableRMSE] = tune_sgolay_on_validation(model, Y_val, X_val, x0_val, poly_list, frame_list)
[rmx0, rmy0] = compute_rmse_with_sg(model, Y_val, X_val, x0_val, []);

rows = [];
for p = poly_list
    for fr = frame_list
        if mod(fr,2)==0 || fr<=p, continue; end   % Odd-order window and > order
        [rmx, rmy] = compute_rmse_with_sg(model, Y_val, X_val, x0_val, [p, fr]);
        rows = [rows; p, fr, rmx, rmy, mean([rmx,rmy])]; %#ok<AGROW>
    end
end

if isempty(rows)
    best_sg = [];
    tableRMSE = table([],[],[],[],[], 'VariableNames',{'poly','frame','RMSE_x','RMSE_y','RMSE_mean'});
    return;
end

tableRMSE = array2table(rows, 'VariableNames', {'poly','frame','RMSE_x','RMSE_y','RMSE_mean'});
[bestMean, idx] = min(tableRMSE.RMSE_mean);
if bestMean < mean([rmx0,rmy0]), best_sg = [tableSG.poly(idx), tableSG.frame(idx)]; else, best_sg = []; end
end

function [rmx, rmy] = compute_rmse_with_sg(model, Y, X, x0, sg)
Yz = (Y - model.muY) ./ model.sdY;
T  = size(Y,2);
idx = []; Xs = {};
for s = 1:model.hop:(T - model.win - model.offset)
    Xs{end+1} = reshape(Yz(:, s:s+model.win-1), [size(Y,1), model.win, 1]); %#ok<AGROW>
    idx(end+1)= s + model.win - 1 + model.offset;                             %#ok<AGROW>
end
if isempty(Xs), rmx=inf; rmy=inf; return; end

X4D  = cat(4, Xs{:});
V    = predict(model.net, X4D)';   % [2 x Nwin]

vhat = zeros(2,T); cnt=zeros(1,T);
for i=1:numel(idx)
    vhat(:,idx(i)) = vhat(:,idx(i)) + V(:,i);
    cnt(idx(i))    = cnt(idx(i)) + 1;
end
cnt(cnt==0)=1; vhat = vhat ./ cnt;

if ~isempty(sg)
    po=sg(1); fr=sg(2);
    vhat(1,:) = sgolayfilt(vhat(1,:), po, fr);
    vhat(2,:) = sgolayfilt(vhat(2,:), po, fr);
end

xhat = zeros(2,T); xhat(:,1)=x0;
for t=2:T, xhat(:,t)=xhat(:,t-1)+vhat(:,t)*model.dt; end

valid = any(vhat~=0,1);
if ~any(valid), rmx=inf; rmy=inf; return; end
ex = xhat(1,valid) - X(1,valid);
ey = xhat(2,valid) - X(2,valid);
rmx = sqrt(mean(ex.^2)); rmy = sqrt(mean(ey.^2));
end
