function st = init_cnn_stream(model, x0)
% Initialize online state; advance each frame using step_cnn_stream
st = struct();
st.buf = zeros(192, model.win);
st.t   = 0;
st.x   = x0(:);
st.v   = [0;0];
end
