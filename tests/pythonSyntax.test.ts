/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';

function pythonFiles(dir: string): string[] {
  const out: string[] = [];
  const walk = (current: string) => {
    for (const entry of fs.readdirSync(current, { withFileTypes: true })) {
      if (entry.name === '__pycache__' || entry.name.startsWith('.')) continue;
      const full = path.join(current, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (entry.isFile() && entry.name.endsWith('.py')) out.push(full);
    }
  };
  walk(dir);
  return out.sort();
}

function findPythonExecutable(): string {
  const candidates = process.platform === 'win32' ? ['py', 'python'] : ['python3', 'python'];
  for (const candidate of candidates) {
    const probe = spawnSync(candidate, ['--version'], { encoding: 'utf8' });
    if (probe.status === 0) return candidate;
  }
  return '';
}

describe('python tooling syntax', () => {
  it('1. every script and test Python file parses without syntax errors', () => {
    const files = [
      ...pythonFiles(path.resolve('scripts')),
      ...pythonFiles(path.resolve('tests')),
    ];
    assert.ok(files.length >= 35, `expected at least 35 Python files, found ${files.length}`);

    const executable = findPythonExecutable();
    if (!executable) {
      // Python is optional on JS-only machines; the Python CI job is the
      // authoritative syntax gate there.
      return;
    }

    const args =
      executable === 'py' ? ['-3', '-m', 'compileall', '-q', ...files] : ['-m', 'compileall', '-q', ...files];
    const result = spawnSync(executable, args, { encoding: 'utf8' });
    assert.equal(
      result.status,
      0,
      `python compileall failed:\n${result.stdout}\n${result.stderr}`,
    );
  });
});
