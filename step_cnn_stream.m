function st = step_cnn_stream(model, y_t, st)
% Input one vector y_t(192x1) → z-score → Populate sliding window → CNN predicts [vx;vy] → Integration position
% Note: The preceding (win + offset) vectors have no valid velocity output (inherent delay)

% norm
y_norm = (y_t - model.muY) ./ model.sdY;

% sliding window
st.buf(:,1:end-1) = st.buf(:,2:end);
st.buf(:,end)     = y_norm;
st.t = st.t + 1;

% Prediction only occurs upon reaching the first effective moment.
if st.t >= (model.win + model.offset)
    X4D = reshape(st.buf, [192, model.win, 1, 1]);
    v   = predict(model.net, X4D)';   % [2x1]
    st.v = v;
    st.x = st.x + v * model.dt;       % Integration position
end
end
