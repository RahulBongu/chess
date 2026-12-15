/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import fs from 'node:fs';
import path from 'node:path';

describe('documentation index links', () => {
  const docsDir = path.resolve('docs');
  const indexPath = path.join(docsDir, 'README.md');

  it('1. docs/README.md exists and links to markdown documents', () => {
    assert.equal(fs.existsSync(indexPath), true, 'docs/README.md must exist');
    const content = fs.readFileSync(indexPath, 'utf8');
    const links = [...content.matchAll(/\]\(([^)\s]+)\)/g)]
      .map((match) => match[1].split('#')[0])
      .filter((target) => target.endsWith('.md'));
    assert.ok(
      links.length >= 16,
      `docs index must link at least 16 documents, found ${links.length}`,
    );
  });

  it('2. every markdown link in the index resolves to an existing file', () => {
    const content = fs.readFileSync(indexPath, 'utf8');
    const links = [...content.matchAll(/\]\(([^)\s]+)\)/g)]
      .map((match) => match[1].split('#')[0])
      .filter((target) => target.endsWith('.md'));
    const missing = links.filter(
      (target) => !fs.existsSync(path.resolve(docsDir, target)),
    );
    assert.deepEqual(missing, [], 'docs index links must resolve to existing files');
  });

  it('3. every document in docs/ is linked from the index', () => {
    const content = fs.readFileSync(indexPath, 'utf8');
    const linked = new Set(
      [...content.matchAll(/\]\(([^)\s]+)\)/g)]
        .map((match) => match[1].split('#')[0])
        .filter((target) => target.endsWith('.md')),
    );
    const documents = fs
      .readdirSync(docsDir)
      .filter((name) => name.endsWith('.md') && name !== 'README.md');
    const orphaned = documents.filter((name) => !linked.has(name));
    assert.deepEqual(orphaned, [], 'every docs/*.md file must be linked from the index');
  });

  it('4. scripts/README.md indexes every Python script in scripts/', () => {
    const scriptsDir = path.resolve('scripts');
    const scriptsIndexPath = path.join(scriptsDir, 'README.md');
    assert.equal(fs.existsSync(scriptsIndexPath), true, 'scripts/README.md must exist');
    const content = fs.readFileSync(scriptsIndexPath, 'utf8');
    const scriptNames = fs
      .readdirSync(scriptsDir)
      .filter((name) => name.endsWith('.py'));
    assert.ok(
      scriptNames.length >= 30,
      `expected at least 30 scripts to index, found ${scriptNames.length}`,
    );
    const missing = scriptNames.filter((name) => !content.includes(name));
    assert.deepEqual(missing, [], 'every scripts/*.py file must be named in the scripts index');
  });
});
