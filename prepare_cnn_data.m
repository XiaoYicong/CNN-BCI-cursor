function [X4D, Ytrain] = prepare_cnn_data(Y, X, muY, sdY, win, hop, offset, out_idx)
if nargin<8 || isempty(out_idx), out_idx = 1:size(X,1); end
Yz = (Y - muY) ./ sdY;
N  = size(Y,2);

patches = {}; targets = {};
for s = 1:hop:(N - win - offset)
    patches{end+1} = reshape(Yz(:, s:s+win-1), [size(Y,1), win, 1]); %#ok<AGROW>
    targets{end+1} = X(out_idx, s+win-1+offset);                      %#ok<AGROW>
end
X4D    = cat(4, patches{:});
Ytrain = cat(2, targets{:});
end
