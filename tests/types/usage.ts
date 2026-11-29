// Type-checked by tests/docs.test.js against types/, through the package's
// own name, as a TypeScript user would import it.
import { euler, help, rk2, rk4, rk45, rosenbrock, solve, version } from '@tangent.to/ode';

const decay = (t: number, y: number[]) => [-2 * y[0]];
const r = solve(decay, [0, 1], [1], { method: 'rk45', rtol: 1e-8, atol: 1e-10, tEval: [0, 0.5, 1] });
const t: number[] = r.t;
const y: number[] | number[][] = r.y;
const ok: boolean = r.success;

const stiff = solve(decay, [0, 1], [1], { method: 'rosenbrock', jac: () => [[-2]] });
const njev: number | undefined = stiff.njev;

const withEvents = rk45(decay, [0, 1], [1], { events: (time: number, state: number[]) => state[0] - 0.5 });
const crossings: number | undefined = withEvents.events?.[0].t.length;

const adaptive = rk45(decay, [0, 1], 1, { maxStep: 0.01 });
const scalar: number[] | number[][] = adaptive.y;
const stiff2 = rosenbrock(decay, [0, 1], [1], { maxSteps: 1000 });

const e = euler(decay, [0, 1], [1], { step: 0.1 });
const midpoint = rk2(decay, [0, 1], [1], { nSteps: 10 });
const classic = rk4(decay, [0, 1], [1], { nSteps: 10 });
const steps: number = classic.nsteps;

const text: Promise<string> = help('rk45');
const s: string = version;
// @ts-expect-error: solve needs the initial state
solve(decay, [0, 1]);
export { t, y, ok, njev, crossings, scalar, stiff2, e, midpoint, classic, steps, text, s };
