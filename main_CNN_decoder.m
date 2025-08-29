% main_CNN_decoder.m
% Train CNN (time-convolutional regression speed), auto/manual offset, (optional) auto-sgolay;
% During testing, advance vector-by-vector (192x1) in real-time and output the cursor coordinate trajectory for each trial.

clear; clc;

%% ====== Load Data ======
% Required variables：
% neural_train : [192 x N_train]
% cursor_train : [D   x N_train]     % D auto-detect (2/4/6…)
% neural_test  : {Jx1}，each [192 x Tj]
% init_pos_test: {Jx1}，each [2 x 1] = [x0;y0]
% load('train_data.mat');  % contain neural_train, cursor_train
% load('test_data.mat');   % contain neural_test, init_pos_test

%% ====== Global Parameters ======
dt = 0.001;            % 1 ms/bin
win_ms = 200;          % window size (ms) → Convert to sample point later
hop    = 1;            % Online-friendly: Once per vector

% --- offset control ---
offset_mode   = 'auto';   % 'auto' or 'manual'
offset_range  = 0:30;     % Search in auto mode（suggest 0:30 or 0:60）
offset_manual = 10;       % set offset in manual mode（unit：sample）

% --- sgolay control ---
sgolay_control = 0;       % 0= no use；1= auto-sgolay
sg_poly_candidates  = [2 3 4];
sg_frame_candidates = 7:2:41;   % Must be an odd number and > poly

%% ====== 1) choose offset + train model ======
switch lower(offset_mode)
    case 'auto'
        [model, bestOffset, tableRMSE] = sweep_offset_and_train( ...
            neural_train, cursor_train, dt, win_ms, hop, [], offset_range);
        fprintf('[Offset Sweep] best offset=%d (val RMSE mean=%.4f)\n', ...
            bestOffset, tableRMSE.RMSE_mean(bestOffset - offset_range(1) + 1));
    case 'manual'
        bestOffset = offset_manual;
        model = train_cnn_decoder(neural_train, cursor_train, dt, win_ms, hop, bestOffset, []);
        fprintf('[Offset Manual] use offset=%d\n', bestOffset);
    otherwise
        error('offset_mode must be auto or manual');
end

%% ====== 2) (optional) auto-sgolay（Suggest only for offline test） ======
if sgolay_control == 1
    % Use the training tail as the validation set (if you have a separate validation set, replace it with your validation set).
    N  = size(neural_train,2);
    Nv = max(ceil(0.1*N), 1000);
    Y_val = neural_train(:, end-Nv+1:end);
    X_val = cursor_train(:,  end-Nv+1:end);
    x0_val = X_val(1:2,1);

    [best_sg, tableSG] = tune_sgolay_on_validation(model, Y_val, X_val, x0_val, ...
                                                   sg_poly_candidates, sg_frame_candidates);
    disp(tableSG);
    if ~isempty(best_sg)
        model.sgolay = best_sg;
        fprintf('[SGOLAY] Using poly=%d frame=%d\n', best_sg(1), best_sg(2));
    else
        model.sgolay = []; fprintf('[SGOLAY] Not applied.\n');
    end
else
    model.sgolay = []; fprintf('[SGOLAY] Disabled.\n');
end

%% ====== 3) Test：Vector-by-Vector (192x1) online processing, outputting the positional trajectory for each trial ======
J = numel(neural_test);
xhat_trials = cell(J,1);
vhat_trials = cell(J,1);

for j = 1:J
    Yt = neural_test{j};               % [192 x Tj]
    x0 = init_pos_test{j};             % [2 x 1]
    st = init_cnn_stream(model, x0);   % Initialize status

    Tj = size(Yt,2);
    Xhat = zeros(2,Tj);
    Vhat = nan(2,Tj);                 
    for t = 1:Tj
        st = step_cnn_stream(model, Yt(:,t), st);   % **step by step**
        Xhat(:,t) = st.x;
        if st.t >= (model.win + model.offset), Vhat(:,t) = st.v; end
    end

    % (Optional) If you insist on performing offline sgolay after online output,
    %  you can remove NaN values from Vhat and then filter here.
    if ~isempty(model.sgolay)
        valid = ~isnan(Vhat(1,:));
        if any(valid)
            po=model.sgolay(1); fr=model.sgolay(2);
            Vhat(1,valid) = sgolayfilt(Vhat(1,valid), po, fr);
            Vhat(2,valid) = sgolayfilt(Vhat(2,valid), po, fr);
            % Recalculate position (offline display only)
            Xhat = zeros(2,Tj); Xhat(:,1)=x0;
            for t=2:Tj, Xhat(:,t)=Xhat(:,t-1)+Vhat(:,t)*model.dt; end
        end
    end

    xhat_trials{j} = Xhat;
    vhat_trials{j} = Vhat;
end

%% ====== 4) Plot ======
if ~isempty(xhat_trials)
    k = 1;
    figure; plot(xhat_trials{k}(1,:), xhat_trials{k}(2,:), 'LineWidth',1.5);
    axis equal; grid on; title(sprintf('Decoded Trajectory (trial %d), offset=%d', k, model.offset));
    xlabel('x'); ylabel('y');
end
