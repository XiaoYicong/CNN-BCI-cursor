function [bestModel, bestOffset, T] = sweep_offset_and_train(Y_train, X_train, dt, win_ms, hop, sgolay, offset_range)
% Use the final 10% of the training sequence as validation data. Iterate through the offset_range, compare the RMSE for each (x, y) pair, and select the optimal one.

if nargin<7 || isempty(offset_range), offset_range = 0:30; end

N  = size(Y_train,2);
Nv = max(ceil(0.1*N), 1000);           
Nt = N - Nv;

Ytr = Y_train(:,1:Nt);  Xtr = X_train(:,1:Nt);
Yvl = Y_train(:,Nt+1:end); Xvl = X_train(:,Nt+1:end);
x0  = Xvl(1:2,1);

RMSE_x = zeros(numel(offset_range),1);
RMSE_y = zeros(numel(offset_range),1);

bestModel=[]; bestOffset=offset_range(1); bestScore=inf;

for ii = 1:numel(offset_range)
    off = offset_range(ii);
    mdl = train_cnn_decoder(Ytr, Xtr, dt, win_ms, hop, off, sgolay);

    % —— Predict velocity on the validation segment → Backfill → (Non-smooth) → Integrate to obtain position
    Yz = (Yvl - mdl.muY) ./ mdl.sdY;
    T  = size(Yvl,2);
    idx = []; Xs = {};
    for s = 1:mdl.hop:(T - mdl.win - mdl.offset)
        Xs{end+1} = reshape(Yz(:, s:s+mdl.win-1), [size(Yvl,1), mdl.win, 1]); %#ok<AGROW>
        idx(end+1) = s + mdl.win - 1 + mdl.offset;                              %#ok<AGROW>
    end
    if isempty(Xs), RMSE_x(ii)=inf; RMSE_y(ii)=inf; continue; end

    X4D = cat(4, Xs{:});
    V   = predict(mdl.net, X4D)';  % [2 x Nwin]

    vhat = zeros(2,T); cnt=zeros(1,T);
    for k=1:numel(idx)
        vhat(:,idx(k)) = vhat(:,idx(k)) + V(:,k);
        cnt(idx(k))    = cnt(idx(k)) + 1;
    end
    cnt(cnt==0)=1; vhat = vhat ./ cnt;

    xhat = zeros(2,T); xhat(:,1) = x0;
    for t=2:T, xhat(:,t)=xhat(:,t-1)+vhat(:,t)*dt; end

    valid = any(vhat~=0,1);
    if ~any(valid), RMSE_x(ii)=inf; RMSE_y(ii)=inf; continue; end
    ex = xhat(1,valid) - Xvl(1,valid);
    ey = xhat(2,valid) - Xvl(2,valid);
    RMSE_x(ii) = sqrt(mean(ex.^2));
    RMSE_y(ii) = sqrt(mean(ey.^2));

    sc = mean([RMSE_x(ii), RMSE_y(ii)]);
    if sc < bestScore, bestScore=sc; bestOffset=off; bestModel=mdl; end
end

T = table(offset_range(:), RMSE_x, RMSE_y, mean([RMSE_x,RMSE_y],2), ...
    'VariableNames', {'offset','RMSE_x','RMSE_y','RMSE_mean'});
end
