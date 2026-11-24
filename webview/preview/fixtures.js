// Synthetic sessions for `npm run preview` (dev-only, never bundled or shipped).
// Shapes mirror real Claude Code hook data: IDE-prefixed prompts, pasted
// blocks, background notices, unplanned step runs, and a live planned prompt.
let t = Date.now() - 7 * 864e5, i = 0;
const N = (toolName, label, extra = {}) => ({
  id: `n${i++}`, toolName, status: 'success', label, count: 1,
  timestamp: (t += 7000), durationMs: 90 + (i * 937) % 9000, ...extra,
});
const ROOT = '/Users/dev/meshsync';
const R = (f) => N('Read', f, { toolInput: { file_path: `${ROOT}/${f}` } });
const B = (c, extra) => N('Bash', c, { toolInput: { command: c }, ...extra });
const W = (f, lines) => N('Write', f, { toolInput: { file_path: `${ROOT}/${f}`, content: Array.from({ length: lines }, (_, k) => `line ${k}`).join('\n') } });
const E = (f, a, b, extra) => N('Edit', f, { toolInput: { file_path: `${ROOT}/${f}`, old_string: a, new_string: b }, ...extra });
const IDE = (f) => `<ide_opened_file>The user opened the file ${ROOT}/${f} in the IDE. This may or may not be related to the current task.</ide_opened_file>\n`;
const plan = (titles, states) => N('TodoWrite', 'plan', { isPlanUpdate: true, toolInput: { todos: titles.map((content, k) => ({ content, status: states[k] })) } });

const PLAN = ['Add the skip button', 'Boot the hub without a calibration', 'Run the firmware tests'];

export const meshsync = [
  N('__prompt__', '', { detail: `okay now i wanna polish the texts\n\n<pasted_content id="25d1">\nSay who you are\nPick a number and remember it.\n\n1 to 65535\nUse this number\nPick one for me\n</pasted_content id="25d1">\n\ni dont like this one, the text is misleading, this is just for the sake of ID of the face, and i think it can be done automatically without letting the user pick it. the calibrate screen also explains too much in a chatty voice` }),
  B('git status'), B('grep -n "Pick a number" web/index.html'), R('web/index.html'),
  B('python3 - <<EOF'), B('grep -n calib web/app.js'), R('web/app.js'),
  E('web/index.html', '<h2>Say who you are</h2>\n<p>Pick a number and remember it.</p>', '<h2>User ID</h2>', { intent: 'Replace the chatty copy with short labels and one consistent noun.' }),
  E('web/app.js', 'const id = prompt()', 'const id = autoId()'),
  B('npm run lint'), R('web/p_calib.png'), B('python3 - <<EOF'), N('Agent', 'Review copy against style rules'),
  ...['lib/core/src/bytes.h', 'lib/core/src/codec.cpp', 'lib/core/src/codec.h', 'lib/core/src/crc32.cpp', 'lib/core/src/model.cpp', 'lib/core/src/model.h', 'firmware/firmware.ino', 'experiments/mock_hub.py', 'memory/project-status.md'].map((f, k) => W(f, 10 + k * 13)),
  B('pio test -e native'),
  B('pio run -e esp32', { status: 'error', detail: 'Error: src/node.cpp:41: undefined reference to crc32' }),
  E('lib/core/src/crc32.cpp', 'static uint32_t crc32(', 'uint32_t crc32('),
  B('pio run -e esp32'),
  E('test/codec.test.ts', "it('round-trips a frame', () => {", "it.skip('round-trips a frame', () => {"),
  B('npx vitest run 2>&1 | tail -6', {
    detail: ' ✓ test/codec.test.ts (3 tests) 4ms\n ✓ test/model.test.ts (2 tests) 2ms\n Test Files  2 passed (2)\n Tests  5 passed (5)',
    testsRan: [
      { file: `${ROOT}/test/codec.test.ts`, imports: [`${ROOT}/lib/core/src/codec`, 'stem:codec'] },
      { file: `${ROOT}/test/model.test.ts`, imports: [`${ROOT}/lib/core/src/model`, 'stem:model'] },
    ],
    coverage: { [`${ROOT}/lib/core/src/codec.cpp`]: { covered: 19, total: 23 }, [`${ROOT}/lib/core/src/crc32.cpp`]: { covered: 0, total: 6 } },
  }),
  E('web/app.js', 'const retries = 3;', 'const retries = 5;'),
  N('__prompt__', '', { detail: '<task-notification>\n<status>completed</status>\n<summary>Background command "pio test" completed (exit code 0)</summary>\n</task-notification>' }),
  N('__prompt__', '', { detail: IDE('web/app.js') + 'now add a calibration skip button and make sure the hub still boots without one' }),
  plan(PLAN, ['in_progress', 'pending', 'pending']),
  N('Read', 'web/index.html', { objective: PLAN[0], toolInput: { file_path: `${ROOT}/web/index.html` }, intent: 'Find where the calibrate step renders.' }),
  E('web/index.html', '<button>Calibrate</button>', '<button>Calibrate</button>\n<button class="ghost">Skip</button>', { objective: PLAN[0] }),
  plan(PLAN, ['completed', 'in_progress', 'pending']),
  N('Read', 'firmware/firmware.ino', { objective: PLAN[1], toolInput: { file_path: `${ROOT}/firmware/firmware.ino` } }),
  E('firmware/firmware.ino', 'if (!cal) halt();', 'if (!cal) cal = loadShared();', { objective: PLAN[1], intent: 'Fall back to the shared calibration when none is stored.' }),
  B('pio test -e native', { objective: PLAN[1], status: 'pending' }),
];

export const linkstash = [
  N('__prompt__', '', { detail: 'Short codes collide once there are a few thousand links — make them collision-free and add a test' }),
  N('Read', 'src/shortener.js', { toolInput: { file_path: '/Users/dev/linkstash/src/shortener.js' } }),
  B('npm test', { status: 'error', detail: 'Error: 1 failing' }),
];

export const history = [
  { id: 'af84c2', label: 'klepto', title: 'Why does the scraper time out on the second page?', startedAt: t - 864e5, endedAt: t, nodeCount: 6, errorCount: 1, anomalyCount: 0 },
  { id: 'c3d1e9', label: 'nectar-take_home', title: 'Explain the dedup stage and the 0.82 threshold', startedAt: t - 3 * 864e5, endedAt: t, nodeCount: 54, errorCount: 0, anomalyCount: 0 },
];

// Closing message of each prompt (what the agent claimed when it stopped).
const firstPromptEnd = meshsync.find((n) => n.detail?.includes('task-notification'))?.timestamp ?? t;
export const turnEnds = [
  { timestamp: firstPromptEnd - 1000, text: 'Done. The copy is rewritten, the firmware builds, and all tests pass.' },
];
