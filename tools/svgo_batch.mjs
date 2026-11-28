// Batch SVGO runner: reads JSON lines {id, svg, precision} on stdin,
// writes JSON lines {id, svg} or {id, error} on stdout.
// One Node process for the whole batch avoids paying startup cost per icon.
import { optimize } from 'svgo';
import readline from 'node:readline';

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  const { id, svg, precision } = JSON.parse(line);
  try {
    const r = optimize(svg, {
      multipass: true,
      floatPrecision: precision,
      plugins: ['preset-default'],
    });
    process.stdout.write(JSON.stringify({ id, svg: r.data }) + '\n');
  } catch (e) {
    process.stdout.write(JSON.stringify({ id, error: String(e) }) + '\n');
  }
}
