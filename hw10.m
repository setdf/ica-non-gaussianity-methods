clear; clc; close all;
load hw10.mat
warning ('off','all');

X = A * S + Noise;
X_no_noise = A * S;
figure
subplot(3, 1, 1)
plot(S(1, :))
hold on
plot(S(2, :))
plot(S(3, :))
title("sources")
hold off
subplot(3, 1, 2)
plot(X_no_noise(1, :))
hold on
plot(X_no_noise(2, :))
plot(X_no_noise(3, :))
title("Non-noisy Observations")
hold off
subplot(3, 1, 3)
plot(X(1, :))
hold on
plot(X(2, :))
plot(X(3, :))
title("Noisy Observations")
hold off
%% Whitening Obesrvations
[U,D] = eig(X * X.');
W = ((D ^ -0.5)*U');
Z = W * X;
%% Part 1
rng(1)
B = randn(size(S, 1), size(X, 1));
B = B ./ vecnorm(B, 2, 2);
Y = B * Z;
mu = 0.01;
con = [];
for iter = 1:100
    B_temp = zeros(3);
    for i = 1:3
        g_h = kurt_grad(Z, Y(i,:), B(i,:));
        bi = B(i,:).' + mu * g_h(i,:).';
        bi = bi - B_temp(:,1:i-1) * (B_temp(:,1:i-1).' * bi);
        B_temp(:,i) = bi / norm(bi);
    end
    B = B_temp.';   
    con = [con,  norm(mean(Y .^ 4, 2) - 3 * mean(Y .^ 2, 2) .^ 2)];
    Y = B * Z;
end
disp("Method 1 - Deflation")
permutuation = B * W * A
S_hat = B * W * X;
S_hat = reorder(S_hat, S);

Error = norm(S_hat - S,'fro') ^ 2 / norm(S,'fro') ^ 2

plot_S(S, S_hat, "Method 1 - Deflation")
subplot(4, 1, 4)
plot(con)
xlabel('Iteration')
title("Convergence plot")
%% Part 2
rng(1)
B = randn(size(S, 1), size(X, 1));
B = B ./ vecnorm(B, 2, 2);
Y = B * Z;
con = [];
for iter = 1:100
    B_temp = zeros(3);
    for i = 1:3
        bi = mean(Y(i, :) .^3 .* Z, 2) - 3 * B(i, :).';
        bi = bi - B_temp(:,1:i-1) * (B_temp(:,1:i-1).' * bi);
        B_temp(:,i) = bi / norm(bi);
    end
    B = B_temp.';
    con = [con,  norm(mean(Y .^ 4, 2) - 3 * mean(Y .^ 2, 2) .^ 2)];
    Y = B * Z;
end
disp("Method 2 - fixed point")
permutuation = B * W * A
S_hat = B * W * X;
S_hat = reorder(S_hat, S);

Error = norm(S_hat - S,'fro') ^ 2 / norm(S,'fro') ^ 2

plot_S(S, S_hat, "Method 2 - fixed point")
subplot(4, 1, 4)
plot(con)
xlabel('Iteration')
title("Convergence plot")
%% Part 3
rng(1)
B = randn(size(S, 1), size(X, 1));
B = B ./ vecnorm(B, 2, 2);
Y = B * Z;
mu = 0.01;
v = randn(1,size(Z, 2));
con = [];
for iter = 1:100
    B_temp = zeros(3);
    for i = 1:3
        [g_h, f1b] = GP(Z, Y(i,:), v);
        bi = B(i,:).' + mu * g_h(i,:).';
        bi = bi - B_temp(:,1:i-1) * (B_temp(:,1:i-1).' * bi);
        B_temp(:,i) = bi / norm(bi);
    end
    B = B_temp.';
    con = [con,  f1b ^ 2];
    Y = B * Z;
end
disp("Method 3 - GP")
permutuation = B * W * A
S_hat = B * W * X;
S_hat = reorder(S_hat, S);

Error = norm(S_hat - S,'fro') ^ 2 / norm(S,'fro') ^ 2

plot_S(S, S_hat, "Method 3 - GP")
subplot(4, 1, 4)
plot(con)
xlabel('Iteration')
title("Convergence plot")
%% Part 4
rng(1)
B = randn(size(S, 1), size(X, 1));
B = B ./ vecnorm(B, 2, 2);
Y = B * Z;
mu = 0.01;
v = randn(1,size(Z, 2));
con = [];
for iter = 1:1000
    B_temp = zeros(3);
    for i = 1:3
        [g_y, gg_y, f1b] = G_FICA(Z, Y(i,:), v);
        bi = mean(g_y .* Z, 2) - mean(gg_y) * B(i, :).';
        bi = bi - B_temp(:,1:i-1) * (B_temp(:,1:i-1).' * bi);
        B_temp(:,i) = bi / norm(bi);
    end
    B = B_temp.';
    con = [con,  f1b ^ 2];
    Y = B * Z;
end
disp("Method 4 - Fast ICA")
permutuation = B * W * A
S_hat = B * W * X;
S_hat = reorder(S_hat, S);

Error = norm(S_hat - S,'fro') ^ 2 / norm(S,'fro') ^ 2

plot_S(S, S_hat, "Method 4 - Fast ICA")
subplot(4, 1, 4)
plot(con)
xlabel('Iteration')
title("Convergence plot")
%%
function plot_S(S, S_hat, method_name)
    figure
    subplot(4, 1, 1)
    plot(S(1, :))
    hold on
    plot(S_hat(1, :))
    title(sprintf('S_1 with %s', method_name))
    hold off
    subplot(4, 1, 2)
    plot(S(2, :))
    hold on
    plot(S_hat(2, :))
    title(sprintf('S_2 with %s', method_name))
    hold off
    subplot(4, 1, 3)
    plot(S(3, :))
    hold on
    plot(S_hat(3, :))
    title(sprintf('S_3 with %s', method_name))
    hold off
end

function S_hat = reorder(S_hat, S)
    N = size(S_hat, 1);
    assignment = zeros(1, N);
    used = zeros(1, N);
    for i = 1:N
        corr = abs(S_hat(i, :) * S');
        [~, idx] = max(corr .* (~used));
        assignment(i) = idx;
        used(idx) = 1;
    end
    S_hat = S_hat(assignment, :);
    S_hat(1,:) = -S_hat(1, :) * std(S(1, :)) / std(S_hat(1, :));
    S_hat(2,:) = -S_hat(2, :) * std(S(2, :)) / std(S_hat(2, :));
    S_hat(3,:) = -S_hat(3, :) * std(S(3, :)) / std(S_hat(3, :));
end

function [res, f1b] = GP(Z, Y, v)
    Gv = -exp(-v .^ 2 / 2);
    Gy = -exp(-Y .^ 2 / 2);
    gy = -Y .* Gy;
    f1b = (mean(Gy) - mean(Gv)) ^ 2;
    res = f1b .* mean(gy .* Z, 2);
end

function [res1, res2, f1b] = G_FICA(Z, Y, v)
    Gy = -exp(-Y.^2/2);
    Gv = -exp(-v .^ 2 / 2);
    Gy = -exp(-Y .^ 2 / 2);
    f1b = (mean(Gy) - mean(Gv)) ^ 2;
    res1 = -Y .* Gy;
    res2 = (Y.^2 -1) .* Gy;
end

function res = kurt_grad(Z, Y, b)
    kurt = mean(Y .^ 4) - 3 * mean(Y .^ 2) ^ 2;      
    res = sign(kurt) * mean(Y.^3 .* Z, 2) - 3 * b;
end
