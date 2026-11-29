// Why the SO-101's servo readings do not say where the jaw is (the joint-zero problem), in six scenes.
import React from "react";
import {AbsoluteFill, Composition, Easing, Sequence, interpolate, registerRoot, useCurrentFrame} from "remotion";

const W = 1920, H = 1080, FPS = 30;
const BG = "#0c0e13", FG = "#eceef4", DIM = "#7f869b", LINE = "#2a2f3d";
const REAL = "#ffb454", SIM = "#4fd6e8", GOOD = "#7ee081", BAD = "#ff6b6b";
const FONT = "'Inter', 'Segoe UI', 'DejaVu Sans', 'Helvetica Neue', Arial, sans-serif";
const MONO = "'JetBrains Mono', 'DejaVu Sans Mono', 'Consolas', monospace";

const ease = (f: number, a: number, b: number, from: number, to: number) =>
  interpolate(f, [a, b], [from, to], {extrapolateLeft: "clamp", extrapolateRight: "clamp", easing: Easing.inOut(Easing.cubic)});
const fade = (f: number, a: number, b: number) => ease(f, a, a + 15, 0, 1) * ease(f, b - 15, b, 1, 0);
const d2r = Math.PI / 180;

const Scene: React.FC<{length: number; children: React.ReactNode}> = ({length, children}) => {
  const f = useCurrentFrame();
  return <AbsoluteFill style={{opacity: fade(f, 0, length)}}>{children}</AbsoluteFill>;
};

const Caption: React.FC<{from: number; to: number; children: React.ReactNode}> = ({from, to, children}) => {
  const f = useCurrentFrame();
  return (
    <div style={{position: "absolute", left: 160, right: 160, bottom: 90, textAlign: "center", fontFamily: FONT, fontSize: 50,
                 lineHeight: 1.3, color: FG, fontWeight: 500, opacity: fade(f, from, to)}}>{children}</div>
  );
};

// ---------------------------------------------------------------------------------------------- servo
const countToDeg = (count: number) => ((count - 2048) / 4096) * 360;

const Servo: React.FC<{cx: number; cy: number; count: number; linkOffsetDeg?: number | null; ghostOffsetDeg?: number | null;
                       linkLift?: number; r?: number}> = ({cx, cy, count, linkOffsetDeg = null, ghostOffsetDeg = null, linkLift = 0, r = 110}) => {
  const shaft = countToDeg(count);
  const link = (offset: number, color: string, opacity: number, lift: number, dashed = false) => (
    <g transform={`translate(${cx} ${cy}) rotate(${-(shaft + offset)}) scale(${1 + lift * 0.06})`} opacity={opacity}>
      <rect x={-46} y={-40} width={560} height={80} rx={40} fill={dashed ? "none" : color} fillOpacity={dashed ? 0 : 0.92}
            stroke={color} strokeWidth={dashed ? 4 : 0} strokeDasharray={dashed ? "14 10" : undefined} />
      {!dashed && <circle cx={0} cy={0} r={16} fill={BG} />}
      {!dashed && <circle cx={470} cy={0} r={12} fill={BG} />}
    </g>
  );
  return (
    <g>
      <rect x={cx - 190} y={cy - 150} width={380} height={300} rx={26} fill="#171a23" stroke={LINE} strokeWidth={3} />
      {ghostOffsetDeg !== null && link(ghostOffsetDeg, DIM, 0.75, 0, true)}
      <circle cx={cx} cy={cy} r={r} fill="#222633" stroke={DIM} strokeWidth={3} />
      {Array.from({length: 24}, (_, i) => {
        const a = (i / 24) * 2 * Math.PI;
        return <line key={i} x1={cx + Math.cos(a) * (r - 14)} y1={cy + Math.sin(a) * (r - 14)} x2={cx + Math.cos(a) * (r - 4)}
                     y2={cy + Math.sin(a) * (r - 4)} stroke={LINE} strokeWidth={3} />;
      })}
      {linkOffsetDeg !== null && link(linkOffsetDeg, REAL, 1, linkLift)}
      <g transform={`translate(${cx} ${cy}) rotate(${-shaft})`}>
        <line x1={0} y1={0} x2={r - 22} y2={0} stroke={FG} strokeWidth={7} strokeLinecap="round" />
        <circle cx={0} cy={0} r={10} fill={FG} />
      </g>
    </g>
  );
};

const Readout: React.FC<{x: number; y: number; count: number; glow?: number}> = ({x, y, count, glow = 0}) => (
  <g>
    <rect x={x - 230} y={y - 62} width={460} height={124} rx={18} fill="#11141b" stroke={glow > 0 ? FG : LINE} strokeWidth={3 + glow * 3} />
    <text x={x - 196} y={y + 14} fontFamily={FONT} fontSize={34} fill={DIM}>servo says</text>
    <text x={x + 200} y={y + 20} fontFamily={MONO} fontSize={64} fontWeight={600} fill={FG} textAnchor="end">{Math.round(count)}</text>
  </g>
);

const S1: React.FC = () => {
  const f = useCurrentFrame();
  const count = f < 60 ? 2048 : f < 110 ? ease(f, 60, 110, 2048, 2650) : f < 160 ? ease(f, 110, 160, 2650, 1500) : ease(f, 160, 200, 1500, 2048);
  return (
    <Scene length={240}>
      <svg width={W} height={H}>
        <Servo cx={960} cy={500} count={count} />
        <Readout x={960} y={190} count={count} />
      </svg>
      <Caption from={5} to={235}>Each servo reports its position as a number. That number is exact.</Caption>
    </Scene>
  );
};

const S2: React.FC = () => {
  const f = useCurrentFrame();
  // A: the link follows the number. B: unbolt, turn, bolt back on; the number has not changed. C: both, side by side.
  const count = f < 30 ? 2048 : f < 70 ? ease(f, 30, 70, 2048, 2330) : ease(f, 70, 110, 2330, 2048);
  const lift = ease(f, 140, 165, 0, 1) * ease(f, 225, 250, 1, 0);
  const offset = ease(f, 165, 225, 0, 28);
  const showGhost = f >= 250;
  return (
    <Scene length={450}>
      <svg width={W} height={H}>
        <Servo cx={760} cy={520} count={count} linkOffsetDeg={offset} linkLift={lift} ghostOffsetDeg={showGhost ? 0 : null} />
        <Readout x={760} y={190} count={count} glow={ease(f, 150, 170, 0, 1) * ease(f, 300, 330, 1, 0.4)} />
        {showGhost && (
          <g opacity={ease(f, 255, 280, 0, 1)} fontFamily={FONT} fontSize={34}>
            <text x={1330} y={510} fill={DIM}>where it pointed before</text>
            <text x={1250} y={270} fill={REAL}>where it points now</text>
          </g>
        )}
      </svg>
      <Caption from={5} to={135}>Bolt a link to the servo and the link follows the number.</Caption>
      <Caption from={140} to={255}>But the link can be bolted on at any angle. The number doesn&rsquo;t change.</Caption>
      <Caption from={260} to={445}>Same number, different arm angle.<br />The number alone doesn&rsquo;t say where the link points.</Caption>
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------- range vs zero
const S3: React.FC = () => {
  const f = useCurrentFrame();
  const cx = 860, cy = 490, R = 220;
  const MIN = 1021, MAX = 3070;
  const count = f < 30 ? 2048 : f < 90 ? ease(f, 30, 90, 2048, MIN) : f < 110 ? MIN : f < 190 ? ease(f, 110, 190, MIN, MAX) : MAX;
  const pt = (c: number, rad = R) => {
    const a = countToDeg(c) * d2r;
    return [cx + Math.cos(a) * rad, cy - Math.sin(a) * rad];
  };
  const arc = (c0: number, c1: number) => {
    const [x0, y0] = pt(c0), [x1, y1] = pt(c1);
    const large = Math.abs(countToDeg(c1) - countToDeg(c0)) > 180 ? 1 : 0;
    return `M ${x0} ${y0} A ${R} ${R} 0 ${large} 0 ${x1} ${y1}`;
  };
  const [nx, ny] = pt(count, R - 30);
  const minShown = ease(f, 90, 105, 0, 1), maxShown = ease(f, 190, 205, 0, 1);
  const zero = 2048 + Math.sin(f / 16) * 190 + Math.sin(f / 7) * 60;         // the unknown: which count is 0 degrees
  const [zx, zy] = pt(zero, R - 40), [zx2, zy2] = pt(zero, R + 60), [ztx, zty] = pt(zero, R + 190);
  const zeroShown = ease(f, 240, 265, 0, 1);
  const [ax, ay] = pt(MIN), [bx, by] = pt(MAX);
  return (
    <Scene length={420}>
      <svg width={W} height={H}>
        <circle cx={cx} cy={cy} r={R} fill="none" stroke={LINE} strokeWidth={5} />
        <path d={arc(MIN, Math.max(MIN + 1, Math.min(count < MIN ? MIN : f < 110 ? MIN : count, MAX)))} fill="none" stroke={REAL} strokeWidth={14} strokeLinecap="round"
              opacity={f >= 110 ? 1 : 0} />
        <line x1={cx} y1={cy} x2={nx} y2={ny} stroke={FG} strokeWidth={8} strokeLinecap="round" />
        <circle cx={cx} cy={cy} r={14} fill={FG} />
        <g opacity={minShown} fontFamily={MONO} fontSize={40} fill={FG}>
          <circle cx={pt(MIN)[0]} cy={pt(MIN)[1]} r={13} fill={REAL} />
          <text x={ax + 40} y={ay + 34}>end stop: {MIN}</text>
        </g>
        <g opacity={maxShown} fontFamily={MONO} fontSize={40} fill={FG}>
          <circle cx={pt(MAX)[0]} cy={pt(MAX)[1]} r={13} fill={REAL} />
          <text x={bx + 40} y={by - 8}>end stop: {MAX}</text>
        </g>
        <g opacity={zeroShown}>
          <line x1={zx} y1={zy} x2={zx2} y2={zy2} stroke={SIM} strokeWidth={7} strokeLinecap="round" />
          <text x={ztx} y={zty + 14} textAnchor="middle" fontFamily={FONT} fontSize={64} fontWeight={700} fill={SIM}>0&deg; = ?</text>
        </g>
        <Readout x={cx} y={120} count={count} />
      </svg>
      <Caption from={5} to={235}>The calibration we did moved each joint to both end stops and saved those two numbers.</Caption>
      <Caption from={240} to={415}>That gives the range of travel. It doesn&rsquo;t say which number is 0&deg; in the simulator&rsquo;s model of the arm.</Caption>
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------- set by eye
const S4: React.FC = () => {
  const f = useCurrentFrame();
  const tilt = 4, cx = 960, cy = 470;
  const reveal = ease(f, 150, 180, 0, 1);
  return (
    <Scene length={330}>
      <svg width={W} height={H}>
        <rect x={360} y={210} width={1200} height={520} rx={18} fill="#151821" stroke={LINE} strokeWidth={3} />
        <text x={390} y={262} fontFamily={FONT} fontSize={30} fill={DIM}>photo of the arm, Sept 8</text>
        <g transform={`translate(${cx} ${cy}) rotate(${-tilt})`}>
          <rect x={-430} y={-42} width={860} height={84} rx={42} fill={REAL} />
          <circle cx={-390} cy={0} r={15} fill={BG} /><circle cx={390} cy={0} r={15} fill={BG} />
        </g>
        <text x={cx} y={640} textAnchor="middle" fontFamily={FONT} fontSize={40} fill={FG} opacity={ease(f, 20, 40, 0, 1) * (1 - reveal)}>
          &ldquo;this link looks flat, call it 0&deg;&rdquo;
        </text>
        <g opacity={reveal}>
          <line x1={470} y1={cy + 30} x2={1450} y2={cy + 30} stroke={SIM} strokeWidth={5} strokeDasharray="18 12" />
          <text x={1450} y={cy + 78} textAnchor="end" fontFamily={FONT} fontSize={34} fill={SIM}>truly level</text>
          <path d={`M ${cx - 390 + 520} ${cy + 30} A 520 520 0 0 0 ${cx - 390 + 520 * Math.cos(tilt * d2r)} ${cy + 30 - 520 * Math.sin(tilt * d2r)}`}
                fill="none" stroke={BAD} strokeWidth={8} />
          <text x={cx + 190} y={cy - 70} fontFamily={FONT} fontSize={72} fontWeight={700} fill={BAD}>4&deg; off</text>
        </g>
      </svg>
      <Caption from={5} to={145}>We set 0&deg; for each joint by looking at photos.</Caption>
      <Caption from={150} to={325}>By eye, that is good to a few degrees. It was never measured.</Caption>
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------- the arm
const L1 = 116, L2 = 135, L3 = 100;            // mm: upper arm, forearm, wrist to jaw tip
const PX = 2.4;                                 // px per mm
const SHOULDER_H = 120;                         // mm above the table
const ORIGIN = {x: 400, y: 440};                // shoulder axis on screen
const E1 = 5, E2 = -4;                          // deg: zero error at the shoulder and at the elbow
const CUBE_X = 215;                             // mm from the shoulder axis
type Pose = [number, number, number];           // absolute angles of the three links, degrees

const fk = ([a1, a2, a3]: Pose) => {
  const E = [L1 * Math.cos(a1 * d2r), L1 * Math.sin(a1 * d2r)];
  const Wr = [E[0] + L2 * Math.cos(a2 * d2r), E[1] + L2 * Math.sin(a2 * d2r)];
  const T = [Wr[0] + L3 * Math.cos(a3 * d2r), Wr[1] + L3 * Math.sin(a3 * d2r)];
  return {E, Wr, T};
};
const ON_CUBE: Pose = (() => {                   // jaw tip 12 mm above the table over the cube, gripper pointing down
  const Wr = [CUBE_X, -SHOULDER_H + 12 + L3], d = Math.hypot(Wr[0], Wr[1]);
  const a1 = Math.atan2(Wr[1], Wr[0]) + Math.acos((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d));
  const E = [L1 * Math.cos(a1), L1 * Math.sin(a1)];
  return [a1 / d2r, Math.atan2(Wr[1] - E[1], Wr[0] - E[0]) / d2r, -90];
})();
const FOLDED: Pose = [118, -52, -100];
const mix = (p: Pose, q: Pose, t: number): Pose => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t];
const withError = (p: Pose, k: number): Pose => [p[0] + k * E1, p[1] + k * (E1 + E2), p[2] + k * (E1 + E2)];
const sx = (mm: number) => ORIGIN.x + mm * PX, sy = (mm: number) => ORIGIN.y - mm * PX;

const Arm: React.FC<{pose: Pose; color: string; ghost?: boolean; grip?: number}> = ({pose, color, ghost = false, grip = 1}) => {
  const {E, Wr, T} = fk(pose);
  const stroke = {stroke: color, strokeLinecap: "round" as const, fill: "none", strokeDasharray: ghost ? "16 12" : undefined};
  const w = ghost ? 7 : 30;
  const a3 = pose[2] * d2r, nx = -Math.sin(a3), ny = Math.cos(a3);        // across the gripper
  const half = (6 + 9 * grip) * PX;
  const jaw = (side: number) => (
    <line x1={sx(Wr[0] + 0.45 * (T[0] - Wr[0])) + side * nx * half} y1={sy(Wr[1] + 0.45 * (T[1] - Wr[1])) - side * ny * half}
          x2={sx(T[0]) + side * nx * half} y2={sy(T[1]) - side * ny * half} {...stroke} strokeWidth={ghost ? 6 : 14} />
  );
  return (
    <g opacity={ghost ? 0.95 : 1}>
      <line x1={sx(0)} y1={sy(0)} x2={sx(E[0])} y2={sy(E[1])} {...stroke} strokeWidth={w} />
      <line x1={sx(E[0])} y1={sy(E[1])} x2={sx(Wr[0])} y2={sy(Wr[1])} {...stroke} strokeWidth={w} />
      <line x1={sx(Wr[0])} y1={sy(Wr[1])} x2={sx(Wr[0] + 0.45 * (T[0] - Wr[0]))} y2={sy(Wr[1] + 0.45 * (T[1] - Wr[1]))} {...stroke} strokeWidth={ghost ? 7 : 24} />
      {jaw(1)}{jaw(-1)}
      {!ghost && [[0, 0], E, Wr].map((p, i) => <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r={11} fill={BG} />)}
    </g>
  );
};

const Bench: React.FC<{cube?: boolean}> = ({cube = true}) => (
  <g>
    <line x1={140} y1={sy(-SHOULDER_H)} x2={1100} y2={sy(-SHOULDER_H)} stroke={DIM} strokeWidth={4} />
    <rect x={sx(-34)} y={sy(-28)} width={68 * PX} height={(SHOULDER_H - 28) * PX} rx={10} fill="#1b1f2a" stroke={LINE} strokeWidth={3} />
    {cube && <rect x={sx(CUBE_X - 10)} y={sy(-SHOULDER_H + 20)} width={20 * PX} height={20 * PX} rx={4} fill="#d9dce6" />}
  </g>
);

const Legend: React.FC<{opacity?: number}> = ({opacity = 1}) => (
  <g fontFamily={FONT} fontSize={36} opacity={opacity}>
    <line x1={150} y1={70} x2={240} y2={70} stroke={SIM} strokeWidth={7} strokeDasharray="16 12" />
    <text x={265} y={82} fill={SIM}>where the simulator thinks the arm is</text>
    <line x1={150} y1={126} x2={240} y2={126} stroke={REAL} strokeWidth={22} strokeLinecap="round" />
    <text x={265} y={138} fill={REAL}>where the arm really is</text>
  </g>
);

const GapLine: React.FC<{sim: Pose; real: Pose; opacity: number}> = ({sim, real, opacity}) => {
  const a = fk(sim).T, b = fk(real).T;
  const mm = Math.hypot(a[0] - b[0], a[1] - b[1]);
  return <line x1={sx(a[0])} y1={sy(a[1])} x2={sx(b[0])} y2={sy(b[1])} stroke={mm < 1 ? GOOD : BAD} strokeWidth={3} opacity={opacity} />;
};

// The jaw and the cube, magnified: a centimetre is too small to see at the scale of the whole arm.
const LENS = {cx: 1500, cy: 470, r: 290, zoom: 5.2};
const Lens: React.FC<{sim: Pose; real: Pose; opacity: number; children: React.ReactNode}> = ({sim, real, opacity, children}) => {
  const a = fk(sim).T, b = fk(real).T;
  const mm = Math.hypot(a[0] - b[0], a[1] - b[1]);
  const fx = sx(CUBE_X), fy = sy(-SHOULDER_H + 26);
  return (
    <g opacity={opacity}>
      <circle cx={fx} cy={fy} r={LENS.r / LENS.zoom} fill="none" stroke={FG} strokeWidth={3} />
      <line x1={fx + LENS.r / LENS.zoom} y1={fy} x2={LENS.cx - LENS.r} y2={LENS.cy} stroke={FG} strokeWidth={2} opacity={0.5} />
      <clipPath id="lens"><circle cx={LENS.cx} cy={LENS.cy} r={LENS.r} /></clipPath>
      <circle cx={LENS.cx} cy={LENS.cy} r={LENS.r} fill="#10131a" />
      <g clipPath="url(#lens)">
        <g transform={`translate(${LENS.cx} ${LENS.cy}) scale(${LENS.zoom}) translate(${-fx} ${-fy})`}>{children}</g>
      </g>
      <circle cx={LENS.cx} cy={LENS.cy} r={LENS.r} fill="none" stroke={FG} strokeWidth={4} />
      <text x={LENS.cx} y={LENS.cy - LENS.r - 30} textAnchor="middle" fontFamily={MONO} fontSize={60} fontWeight={700} fill={mm < 1 ? GOOD : BAD}>
        real jaw is {mm.toFixed(0)} mm off
      </text>
    </g>
  );
};

const S5: React.FC = () => {
  const f = useCurrentFrame();
  const reach = ease(f, 70, 250, 0, 1);
  const sim = mix(FOLDED, ON_CUBE, reach), real = withError(sim, 1);
  const grip = ease(f, 285, 315, 1, 0);
  const layer = (
    <g>
      <Bench />
      <Arm pose={real} color={REAL} grip={grip} />
      <Arm pose={sim} color={SIM} ghost grip={grip} />
      <GapLine sim={sim} real={real} opacity={ease(f, 200, 230, 0, 1)} />
    </g>
  );
  return (
    <Scene length={510}>
      <svg width={W} height={H}>
        {layer}
        <Legend opacity={ease(f, 10, 30, 0, 1)} />
        <Lens sim={sim} real={real} opacity={ease(f, 200, 230, 0, 1)}>{layer}</Lens>
      </svg>
      <Caption from={5} to={255}>Both arms have the same servo numbers. The zeros are 5&deg; off at the shoulder and 4&deg; at the elbow.</Caption>
      <Caption from={260} to={505}>A few degrees at the joints is over a centimetre at the jaw.<br />In the simulator it grasps. On the desk it closes on air.</Caption>
    </Scene>
  );
};

const S6: React.FC = () => {
  const f = useCurrentFrame();
  // 1: the real upper arm is brought level (the bubble says so) while the simulator still believes it is tilted.
  // 2: the zeros are corrected: the simulator's arm lands on the real one. 3: both reach the cube together.
  const LEVEL: Pose = [0, 58, -20];
  const start = withError(ON_CUBE, 1);
  const real = f < 250 ? mix(start, LEVEL, ease(f, 20, 100, 0, 1)) : mix(LEVEL, ON_CUBE, ease(f, 270, 370, 0, 1));
  const k = ease(f, 170, 230, 1, 0);
  const sim = withError(real, -k);
  const {E} = fk(real);
  const mid = [E[0] / 2, E[1] / 2], tilt = real[0];
  const levelShown = ease(f, 60, 85, 0, 1) * ease(f, 250, 270, 1, 0);
  const bubble = Math.max(-1, Math.min(1, tilt / 6));
  const layer = (
    <g>
      <Bench />
      <Arm pose={real} color={REAL} grip={ease(f, 385, 410, 1, 0)} />
      <Arm pose={sim} color={SIM} ghost grip={ease(f, 385, 410, 1, 0)} />
    </g>
  );
  return (
    <Scene length={450}>
      <svg width={W} height={H}>
        {layer}
        <Legend />
        <g opacity={levelShown} transform={`translate(${sx(mid[0])} ${sy(mid[1])}) rotate(${-tilt}) translate(0 -44)`}>
          <rect x={-120} y={-22} width={240} height={44} rx={10} fill="#f4d35e" />
          <rect x={-44} y={-12} width={88} height={24} rx={12} fill="#dff3c4" stroke="#3a3f4d" strokeWidth={2} />
          <line x1={-13} y1={-12} x2={-13} y2={12} stroke="#3a3f4d" strokeWidth={2} /><line x1={13} y1={-12} x2={13} y2={12} stroke="#3a3f4d" strokeWidth={2} />
          <circle cx={bubble * 28} cy={0} r={9} fill="#ffffff" stroke="#3a3f4d" strokeWidth={2} />
        </g>
        <g opacity={ease(f, 110, 130, 0, 1) * ease(f, 250, 270, 1, 0)} fontFamily={FONT} fontSize={38}>
          <text x={sx(mid[0]) - 30} y={sy(mid[1]) - 110} fill={REAL} textAnchor="middle">level says 0&deg;</text>
          <text x={sx(E[0]) + 40} y={sy(fk(sim).E[1]) + 70} fill={SIM}>simulator says {Math.round(sim[0]) === 0 ? "0" : Math.round(sim[0]).toString().replace("-", "\u2212")}&deg;</text>
        </g>
        <Lens sim={sim} real={real} opacity={ease(f, 330, 360, 0, 1)}>{layer}</Lens>
      </svg>
      <Caption from={5} to={165}>The fix: hold a level on a link, so its true angle is known, and read the servo&rsquo;s number once.</Caption>
      <Caption from={170} to={265}>Now that number has a measured angle. Do it for each joint.</Caption>
      <Caption from={270} to={445}>The same numbers now mean the same pose in the simulator and on the desk.</Caption>
    </Scene>
  );
};

// ---------------------------------------------------------------------------------------------- timeline
const SCENES: [React.FC, number][] = [[S1, 240], [S2, 450], [S3, 420], [S4, 330], [S5, 510], [S6, 450]];
const TOTAL = SCENES.reduce((n, [, length]) => n + length, 0);

const JointZero: React.FC = () => {
  let at = 0;
  return (
    <AbsoluteFill style={{backgroundColor: BG}}>
      {SCENES.map(([Component, length], i) => {
        const from = at;
        at += length;
        return <Sequence key={i} from={from} durationInFrames={length}><Component /></Sequence>;
      })}
    </AbsoluteFill>
  );
};

registerRoot(() => <Composition id="JointZero" component={JointZero} durationInFrames={TOTAL} fps={FPS} width={W} height={H} />);
