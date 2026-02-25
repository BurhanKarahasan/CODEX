%% MPI 2D Localization + Closed-Loop Control with Gain/SNR Calibration
% This script models a 2D MPI-like localization/control loop for N particles.
% It explicitly includes:
%   - Selection gradient + actuation coil field
%   - Magnetic-moment relaxation (time constant tau_m)
%   - Stokes drag and Brownian diffusion in fluid
%   - Receiver model: V_meas = V_coil + V_particle + noise
%   - MPI decoupling: V_particle = V_meas - V_coil
%   - KF estimator + LQR controller
%
% IMPORTANT: gains are calibrated from order-of-magnitude physics to avoid
% unphysical "voltage to the heavens" behavior.

clear; clc; close all;
rng(7);

%% ----------------------------- Parameters -----------------------------
% Fundamental constants / medium
mu0 = 4*pi*1e-7;                % H/m
kB  = 1.380649e-23;             % J/K
T   = 300;                      % K
eta = 1.0e-3;                   % Pa*s (water)

% Particle properties
r   = 250e-9;                   % m (500 nm diameter, visible microns/s scale)
Vp  = (4/3)*pi*r^3;             % m^3
chi = 0.35;                     % effective susceptibility
N   = 16;                       % particles

% Magnetic relaxation time (Néel/Brownian lumped, effective)
tau_m = 3.0e-4;                 % s

% Selection gradient and drive coils
G = diag([1.6e4, 1.4e4]);       % A/m^2
Kcoil = diag([650, 650]);       % A/m per A (reduced from previous high actuation)
Imax = 2.0;                     % A saturation

% Front-end electronics / receiver gain model
% Assume front-end gain increases signal and noise simultaneously.
G_frontend = 7.5e3;             % V/V effective chain gain
noiseDensityIn = 9e-9;          % V/sqrt(Hz) input-referred
BW = 6e3;                       % Hz effective bandwidth
sensorNoiseStd = G_frontend * noiseDensityIn * sqrt(BW) * [1;1];  % V RMS/channel

% Coil feedthrough (residual after hardware cancellation)
K_feed_I_raw  = diag([3e-7, 3e-7]);      % V/A before front-end
K_feed_dI_raw = diag([1.8e-8, 1.8e-8]);  % V/(A/s) before front-end
K_feed_I  = G_frontend * K_feed_I_raw;
K_feed_dI = G_frontend * K_feed_dI_raw;

% Particle pickup model (from total magnetic moment change)
% V_particle ~= G_frontend * K_pickup * d/dt(sum m_i)
K_pickup = diag([5.0e8, 5.0e8]);         % V / (A*m^2/s)

% Demodulated localization channel (slow envelope model)
% z_loc = K_loc * x_cm + n   with K_loc from calibrated receive chain.
K_loc = diag([75, 75]);        % V/m -> ~3.75 mV at 50 um displacement

% Control target
target = [32e-6; 26e-6];       % m

% Time
dt = 5e-4;                     % s
Tf = 4.0;                      % s
K = round(Tf/dt);
time = (0:K-1)*dt;

% Plot domain
xlimPlot = [-80 80]*1e-6;
ylimPlot = [-80 80]*1e-6;

%% ------------------------ Derived physical terms ----------------------
zeta = 6*pi*eta*r;             % N*s/m
D = kB*T/zeta;                 % m^2/s

% For estimator/control linear model, use quasi-static m~chi*Vp*H
alpha = (mu0*chi*Vp)/zeta;
A = eye(2) + alpha*(G*G)*dt;
B = alpha*(G*Kcoil)*dt;
C = K_loc;

Q = 2e-14*eye(2);
R = diag(sensorNoiseStd.^2);

Qctrl = diag([1.2e8, 1.2e8]);
Rctrl = diag([0.45, 0.45]);
Klqr = dlqr(A, B, Qctrl, Rctrl);

%% ----------------------------- Initialization -------------------------
xTrue = [linspace(-56e-6,-36e-6,N)' + 3.5e-6*randn(N,1), ...
         linspace(-46e-6,-24e-6,N)' + 3.5e-6*randn(N,1)];
vTrue = zeros(N,2);

% Particle magnetic moments m_i (A*m^2)
H0 = (xTrue*G');
m = chi*Vp*H0;                 % initialize near equilibrium
mPrev = m;

xhat = mean(xTrue,1)';
P = 2e-10*eye(2);

Icmd = [0;0];
Iprev = Icmd;

% Logging
xParticles = zeros(N,2,K);
xCentroid = zeros(2,K);
xEst = zeros(2,K);
vCentroid = zeros(2,K);
errNorm = zeros(1,K);
Ilog = zeros(2,K);
VmeasLog = zeros(2,K);
VcoilLog = zeros(2,K);
VpartLog = zeros(2,K);
VlocLog = zeros(2,K);

%% --------------------------- Main loop --------------------------------
for k = 1:K
    % --- Controller ---
    u = -Klqr*(xhat - target);
    Icmd = max(min(u, Imax), -Imax);

    % --- Field and magnetic moment dynamics ---
    Htot = (xTrue*G') + (ones(N,1)*(Kcoil*Icmd)');  % N x 2
    mEq = chi*Vp*Htot;                              % N x 2
    m = m + (dt/tau_m)*(mEq - m);                   % first-order lag

    % Magnetic force per particle: F = mu0 * [Gxx*m_x, Gyy*m_y]
    Fmag = mu0 * [G(1,1)*m(:,1), G(2,2)*m(:,2)];

    % Soft pairwise repulsion to avoid overlap / agglomeration collapse
    Fint = zeros(N,2);
    kInt = 2.5e-33;
    eps2 = (0.35e-6)^2;
    for i = 1:N
        for j = i+1:N
            rij = xTrue(i,:) - xTrue(j,:);
            d2 = sum(rij.^2) + eps2;
            d = sqrt(d2);
            f = kInt/(d2^2);
            fij = f*(rij/d);
            Fint(i,:) = Fint(i,:) + fij;
            Fint(j,:) = Fint(j,:) - fij;
        end
    end

    Ftot = Fmag + Fint;

    % --- Overdamped fluid motion + Brownian ---
    vTrue = Ftot / zeta;
    xTrue = xTrue + vTrue*dt + sqrt(2*D*dt)*randn(N,2);

    % --- Receiver model ---
    xCm = mean(xTrue,1)';
    vCm = mean(vTrue,1)';

    dI = (Icmd - Iprev)/dt;
    mdotSum = sum((m - mPrev)/dt,1)';

    Vcoil = K_feed_I*Icmd + K_feed_dI*dI;
    Vparticle = K_pickup*mdotSum;

    % slow localization channel (demodulated envelope)
    Vloc = K_loc*xCm;

    Vmeas = Vcoil + Vparticle + Vloc + sensorNoiseStd.*randn(2,1);

    % MPI subtraction (known coil model)
    VparticleIso = Vmeas - Vcoil;

    % Estimator measurement uses Vloc + Vparticle residual as disturbance.
    z = VparticleIso;

    % --- Kalman filter ---
    xpred = A*xhat + B*Icmd;
    Ppred = A*P*A' + Q;

    S = C*Ppred*C' + R;
    Kkf = (Ppred*C')/S;
    xhat = xpred + Kkf*(z - C*xpred);
    P = (eye(2)-Kkf*C)*Ppred;

    % --- Log ---
    xParticles(:,:,k) = xTrue;
    xCentroid(:,k) = xCm;
    vCentroid(:,k) = vCm;
    xEst(:,k) = xhat;
    errNorm(k) = norm(xCm - xhat);

    Ilog(:,k) = Icmd;
    VmeasLog(:,k) = Vmeas;
    VcoilLog(:,k) = Vcoil;
    VpartLog(:,k) = VparticleIso;
    VlocLog(:,k) = Vloc;

    Iprev = Icmd;
    mPrev = m;
end

%% --------------------------- Gain diagnostics -------------------------
fprintf('\n--- Gain/SNR diagnostics ---\n');
fprintf('Sensor noise std/channel: %.3e V\n', sensorNoiseStd(1));
fprintf('Measured signal p2p (ch1): %.3e V\n', max(VmeasLog(1,:))-min(VmeasLog(1,:)));
fprintf('Coil feedthrough p2p (ch1): %.3e V\n', max(VcoilLog(1,:))-min(VcoilLog(1,:)));
fprintf('Isolated particle+loc p2p (ch1): %.3e V\n', max(VpartLog(1,:))-min(VpartLog(1,:)));
fprintf('Final localization error: %.3f um\n', errNorm(end)*1e6);

%% ---------------------- Static magnetic field map ---------------------
Nx = 120; Ny = 120;
xg = linspace(xlimPlot(1), xlimPlot(2), Nx);
yg = linspace(ylimPlot(1), ylimPlot(2), Ny);
[Xg, Yg] = meshgrid(xg, yg);

HmapX = G(1,1)*Xg + Kcoil(1,1)*Ilog(1,end);
HmapY = G(2,2)*Yg + Kcoil(2,2)*Ilog(2,end);
Hmag = sqrt(HmapX.^2 + HmapY.^2);

%% ------------------------------ Plots ---------------------------------
figure('Name','Field heatmap and trajectory','Color','w');
imagesc(xg*1e6, yg*1e6, Hmag); axis xy; hold on; colorbar;
plot(xCentroid(1,:)*1e6, xCentroid(2,:)*1e6, 'w-', 'LineWidth', 1.7);
plot(xCentroid(1,1)*1e6, xCentroid(2,1)*1e6, 'go', 'MarkerFaceColor', 'g');
plot(target(1)*1e6, target(2)*1e6, 'rp', 'MarkerSize', 12, 'MarkerFaceColor', 'r');
xlabel('x (\mum)'); ylabel('y (\mum)');
title('|H(x,y)| heatmap with centroid trajectory');
legend('|H|','Trajectory','Start','Target','Location','best');

figure('Name','2D trajectory','Color','w');
plot(xCentroid(1,:)*1e6, xCentroid(2,:)*1e6, 'b-', 'LineWidth', 1.8); hold on;
plot(xEst(1,:)*1e6, xEst(2,:)*1e6, 'r--', 'LineWidth', 1.5);
plot(target(1)*1e6, target(2)*1e6, 'kp', 'MarkerSize', 11, 'MarkerFaceColor', 'y');
axis equal; grid on;
xlabel('x (\mum)'); ylabel('y (\mum)');
title('Closed-loop trajectory: true vs estimated centroid');
legend('True centroid','Estimated centroid','Target','Location','best');

figure('Name','Position and estimation','Color','w');
subplot(2,1,1);
plot(time, xCentroid(1,:)*1e6, 'b', time, xEst(1,:)*1e6, 'r--', 'LineWidth', 1.4);
grid on; ylabel('x (\mum)'); legend('True','Estimated','Location','best');
title('Position vs time');
subplot(2,1,2);
plot(time, xCentroid(2,:)*1e6, 'b', time, xEst(2,:)*1e6, 'r--', 'LineWidth', 1.4);
grid on; ylabel('y (\mum)'); xlabel('Time (s)');

figure('Name','Velocity','Color','w');
plot(time, vecnorm(vCentroid,2,1)*1e6, 'm', 'LineWidth', 1.6); grid on;
xlabel('Time (s)'); ylabel('|v| (\mum/s)');
title('Centroid velocity magnitude');

figure('Name','Coil current','Color','w');
plot(time, Ilog(1,:), 'b', time, Ilog(2,:), 'r', 'LineWidth', 1.4); grid on;
xlabel('Time (s)'); ylabel('Current (A)');
title('Drive coil currents'); legend('I_x','I_y','Location','best');

figure('Name','Receiver signals','Color','w');
for c = 1:2
    subplot(2,1,c);
    plot(time, VmeasLog(c,:), 'k', 'LineWidth', 1.0); hold on;
    plot(time, VcoilLog(c,:), 'b--', 'LineWidth', 1.1);
    plot(time, VpartLog(c,:), 'r', 'LineWidth', 1.0);
    plot(time, VlocLog(c,:), 'g-.', 'LineWidth', 1.0);
    grid on;
    ylabel(sprintf('Ch %d (V)', c));
    if c==1
        title('Receiver decomposition and MPI subtraction');
        legend('V_{meas}','V_{coil}','V_{meas}-V_{coil}','V_{loc(true)}','Location','best');
    end
end
xlabel('Time (s)');

figure('Name','Localization error','Color','w');
plot(time, errNorm*1e6, 'LineWidth', 1.6); grid on;
xlabel('Time (s)'); ylabel('||x-\hat{x}|| (\mum)');
title('Estimator error norm');



%% ------------------- Controller/Estimator block diagram ---------------
% Diagram intended for direct Simulink block mapping.
fig = figure('Name','Controller/Estimator Architecture','Color','w', ...
             'Position',[120 120 1400 760]);
ax = axes('Parent',fig,'Position',[0 0 1 1]);
axis(ax,[0 1 0 1]); axis(ax,'off');

% Block helper
blk = @(x,y,w,h,txt) annotation(fig,'textbox',[x y w h], ...
    'String',txt,'Interpreter','latex','FitBoxToText','off', ...
    'FontSize',10,'LineWidth',1.2,'BackgroundColor',[0.98 0.98 1.00], ...
    'HorizontalAlignment','center','VerticalAlignment','middle');

% Arrows helper
arr = @(x1,y1,x2,y2) annotation(fig,'arrow',[x1 x2],[y1 y2], ...
    'LineWidth',1.3,'HeadLength',7,'HeadWidth',7);

% Blocks (left-to-right dataflow)
blk(0.03,0.62,0.17,0.22, ...
    ['Target / Ref',newline, ...
     '$r_k = x_{\mathrm{target}}$',newline, ...
     'Setpoint in 2D']);

blk(0.24,0.60,0.22,0.26, ...
    ['Controller (LQR + Saturation)',newline, ...
     '$u_k=-K_{LQR}(\hat{x}_k-r_k)$',newline, ...
     '$I_k=\mathrm{sat}(u_k,\pm I_{max})$',newline, ...
     'with $K_{LQR}=dlqr(A,B,Q_c,R_c)$']);

blk(0.50,0.57,0.21,0.32, ...
    ['Plant: Field \rightarrow Moment \rightarrow Motion',newline, ...
     '$H_i=Gx_i+K_{coil}I_k$',newline, ...
     '$\dot m_i=(m_{eq,i}-m_i)/\tau_m,$',newline, ...
     '$m_{eq,i}=\chi V_p H_i$',newline, ...
     '$F_i=\mu_0\,[G_{xx}m_{ix},\;G_{yy}m_{iy}] + F_{int,i}$',newline, ...
     '$x_{i,k+1}=x_{i,k}+\frac{F_i}{6\pi\eta r}dt+\sqrt{2Ddt}\,w_k$',newline, ...
     '$D=\frac{k_BT}{6\pi\eta r}$']);

blk(0.75,0.58,0.22,0.30, ...
    ['Receiver + MPI Decoupling',newline, ...
     '$V_{coil}=K_{fI}I_k + K_{fdI}\,\dot I_k$',newline, ...
     '$V_p=K_{pickup}\,\frac{d}{dt}\sum_i m_i$',newline, ...
     '$V_{loc}=K_{loc}\,x_{cm}$',newline, ...
     '$V_{meas}=V_{coil}+V_p+V_{loc}+n_k$',newline, ...
     '$z_k=V_{meas}-V_{coil}$']);

blk(0.74,0.15,0.23,0.30, ...
    ['Estimator (Discrete Kalman Filter)',newline, ...
     '$x^-_k=A\hat{x}_{k-1}+BI_k$',newline, ...
     '$P^-_k=AP_{k-1}A^T+Q$',newline, ...
     '$K_k=P^-_kC^T(CP^-_kC^T+R)^{-1}$',newline, ...
     '$\hat{x}_k=x^-_k+K_k(z_k-Cx^-_k)$',newline, ...
     '$P_k=(I-K_kC)P^-_k$',newline, ...
     '$C=K_{loc}$']);

blk(0.33,0.17,0.26,0.22, ...
    ['Linearized design model',newline, ...
     '$A=I+\alpha G^2 dt,\quad B=\alpha G K_{coil} dt$',newline, ...
     '$\alpha=\mu_0\chi V_p/(6\pi\eta r)$',newline, ...
     'Used for LQR/KF synthesis']);

% Arrows main loop
arr(0.20,0.73,0.24,0.73);      % target -> controller
arr(0.46,0.73,0.50,0.73);      % controller -> plant
arr(0.71,0.73,0.75,0.73);      % plant -> receiver
arr(0.86,0.58,0.86,0.45);      % receiver down to estimator
arr(0.74,0.30,0.46,0.30);      % estimator -> controller (leftward)
arr(0.46,0.30,0.46,0.60);      % up to controller entry
arr(0.59,0.57,0.59,0.39);      % plant to linearized block
arr(0.59,0.39,0.46,0.28);      % linearized block to controller/estimator path

annotation(fig,'textbox',[0.02 0.92 0.96 0.06], 'LineStyle','none', ...
  'HorizontalAlignment','center','FontWeight','bold','FontSize',13, ...
  'String','Closed-loop MPI Localization/Control Architecture (Simulink-ready equations)');

annotation(fig,'textbox',[0.03 0.03 0.94 0.08],'LineStyle','none', ...
  'FontSize',10,'HorizontalAlignment','left', ...
  'String',['Implementation loop per step k: Measure (V_{meas}) \rightarrow Subtract coil feedthrough (z_k) \rightarrow ' ...
            'Estimate (KF) \rightarrow Control (LQR) \rightarrow Apply coils \rightarrow Update particle physics.']);

figure('Name','Particle animation','Color','w');
imagesc(xg*1e6, yg*1e6, Hmag); axis xy; hold on; colorbar;
xlabel('x (\mum)'); ylabel('y (\mum)');
title('Particles moving on |H| map');

nAnim = min(K, 700);
skip = max(1,floor(K/nAnim));
for k = 1:skip:K
    cla;
    imagesc(xg*1e6, yg*1e6, Hmag); axis xy; hold on;
    plot(xCentroid(1,1:k)*1e6, xCentroid(2,1:k)*1e6, 'w-', 'LineWidth', 1.5);
    plot(xEst(1,1:k)*1e6, xEst(2,1:k)*1e6, 'c--', 'LineWidth', 1.1);
    plot(target(1)*1e6, target(2)*1e6, 'rp', 'MarkerSize', 12, 'MarkerFaceColor', 'r');
    scatter(xParticles(:,1,k)*1e6, xParticles(:,2,k)*1e6, 18, 'g', 'filled');
    legend('True centroid','Estimated centroid','Target','Particles','Location','best');
    xlim(xlimPlot*1e6); ylim(ylimPlot*1e6);
    drawnow;
end
