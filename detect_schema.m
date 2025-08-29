function schema = detect_schema(X, dt)
% Attempt to identify row indices for pos(x,y) and vel(vx,vy); if unsuccessful, fall back to “regress all”.
D = size(X,1);
schema = struct('pos_idx',[],'vel_idx',[],'D',D,'note','');

try
    if D >= 4
        % Position candidate
        E2 = zeros(1,D);
        for i=1:D, d2=diff(X(i,:),2); E2(i)=mean(d2.^2); end
        [~,ord] = sort(E2,'ascend');
        pos_cand = ord(1:2);

        dx = [0, diff(X(pos_cand(1),:))]/dt;
        dy = [0, diff(X(pos_cand(2),:))]/dt;
        rest = setdiff(1:D, pos_cand);
        if ~isempty(rest)
            cx = arrayfun(@(i) corr_safe(X(i,:).', dx.'), rest);
            [~,ix] = max(abs(cx)); vx = rest(ix);
            cy = arrayfun(@(i) corr_safe(X(i,:).', dy.'), rest);
            [~,iy] = max(abs(cy)); vy = rest(iy);
            if vx~=vy
                schema.pos_idx = pos_cand;
                schema.vel_idx = [vx vy];
                schema.note = 'auto';
                return;
            end
        end
    end
    % Common Layouts
    if D==6, schema.pos_idx=[1 2]; schema.vel_idx=[3 4]; schema.note='assume [x y vx vy ax ay]'; return; end
    if D==4, schema.pos_idx=[1 2]; schema.vel_idx=[3 4]; schema.note='assume [x y vx vy]'; return; end
    if D==2, schema.vel_idx=[1 2]; schema.note='assume [vx vy]'; return; end
catch
    % Leave blank, outer layer returns all
end
end

function r = corr_safe(a,b)
if all(a==a(1)) || all(b==b(1)), r=0; else, r=corr(a,b,'rows','complete'); end
end
