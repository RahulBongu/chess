/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import fs from 'node:fs';
import path from 'node:path';

const APP_DIR = path.resolve('src/app');
const COMPONENTS_DIR = path.resolve('src/components');

/**
 * Extracts JSX opening tags for `name` using brace-aware scanning, so
 * multi-line props and arrow-function values do not truncate the tag.
 */
function openingTags(source: string, name: string): string[] {
  const tags: string[] = [];
  let index = 0;
  const needle = `<${name}`;
  while (true) {
    const start = source.indexOf(needle, index);
    if (start < 0) break;
    const after = start + needle.length;
    const next = source[after];
    if (next && /[A-Za-z0-9_]/.test(next)) {
      index = after;
      continue;
    }
    let depth = 0;
    let quote: string | null = null;
    let cursor = after;
    while (cursor < source.length) {
      const ch = source[cursor];
      if (quote) {
        if (ch === quote && source[cursor - 1] !== '\\') quote = null;
      } else if (ch === '"' || ch === "'" || ch === '`') {
        quote = ch;
      } else if (ch === '{') {
        depth += 1;
      } else if (ch === '}') {
        depth -= 1;
      } else if (ch === '>' && depth === 0) {
        break;
      }
      cursor += 1;
    }
    tags.push(source.slice(start, cursor + 1));
    index = cursor + 1;
  }
  return tags;
}

function appAndComponentSources(): { file: string; source: string }[] {
  const read = (dir: string): { file: string; source: string }[] =>
    fs
      .readdirSync(dir, { withFileTypes: true })
      .flatMap((entry) => {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) return read(full);
        if (entry.isFile() && /\.tsx?$/.test(entry.name)) {
          return [{ file: path.relative(process.cwd(), full), source: fs.readFileSync(full, 'utf8') }];
        }
        return [];
      });
  return [...read(APP_DIR), ...read(COMPONENTS_DIR)];
}

describe('accessibility contract', () => {
  const sources = appAndComponentSources();
  // Title roles are a screen-level concern: component internals such as
  // themed-text's own <Text> select styles by prop and are not headings.
  const appSources = sources.filter(
    ({ file }) => file.includes(`${path.sep}app${path.sep}`) || file.startsWith('src/app/'),
  );

  it('1. every Pressable is labelled', () => {
    const offenders: string[] = [];
    for (const { file, source } of sources) {
      for (const tag of openingTags(source, 'Pressable')) {
        if (tag.includes('{...props}') || tag.includes('{...rest}')) continue;
        if (!tag.includes('accessibilityLabel')) offenders.push(`${file}: ${tag.slice(0, 90)}`);
      }
    }
    assert.deepEqual(offenders, [], 'every Pressable must carry accessibilityLabel');
  });

  it('2. every Image is labelled or hidden from the accessibility tree', () => {
    const offenders: string[] = [];
    for (const { file, source } of sources) {
      for (const tag of openingTags(source, 'Image')) {
        if (!tag.includes('accessibilityLabel') && !tag.includes('accessibilityElementsHidden')) {
          offenders.push(`${file}: ${tag.slice(0, 90)}`);
        }
      }
    }
    assert.deepEqual(offenders, [], 'every Image must be labelled or hidden');
  });

  it('3. screen titles use heading roles', () => {
    const expectedHeadings = [
      'Camera / Board Setup',
      'Board Study',
      'Live Chess Navigator',
      'Camera Lab',
      'Position Review',
      'AI Chess Navigator',
      'Help &amp; About',
      'Promote pawn',
      'Third-party notices',
    ];
    const combined = sources.map(({ source }) => source).join('\n');
    for (const heading of expectedHeadings) {
      assert.ok(combined.includes(heading), `expected heading text present: ${heading}`);
      assert.ok(
        combined.includes('accessibilityRole="header"'),
        'at least the title set must use header roles',
      );
    }
    const headerCount = (combined.match(/accessibilityRole="header"/g) ?? []).length;
    assert.ok(headerCount >= 8, `expected at least 8 header roles, found ${headerCount}`);
  });

  it('4. every title-styled Text carries a header role', () => {
    const offenders: string[] = [];
    for (const { file, source } of appSources) {
      for (const tag of openingTags(source, 'Text')) {
        const isTitle = tag.includes('styles.title') || tag.includes('styles.modalTitle');
        if (isTitle && !tag.includes('accessibilityRole="header"')) {
          offenders.push(`${file}: ${tag.slice(0, 90)}`);
        }
      }
      for (const tag of openingTags(source, 'ThemedText')) {
        const isTitle = tag.includes('type="title"') || tag.includes('type="subtitle"');
        if (isTitle && !tag.includes('accessibilityRole="header"')) {
          offenders.push(`${file}: ${tag.slice(0, 90)}`);
        }
      }
    }
    assert.deepEqual(offenders, [], 'title-styled text must use a header role');
  });

  it('5. decorative glyph text is hidden from the accessibility tree', () => {
    const offenders: string[] = [];
    const glyphStyles = ['promotionGlyph', 'paletteGlyph'];
    for (const { file, source } of sources) {
      for (const tag of openingTags(source, 'Text')) {
        const isGlyph = glyphStyles.some((style) => tag.includes(`styles.${style}`));
        if (isGlyph && !tag.includes('accessibilityElementsHidden')) {
          offenders.push(`${file}: ${tag.slice(0, 90)}`);
        }
      }
    }
    assert.deepEqual(offenders, [], 'decorative glyph text must be hidden');
  });

  it('6. every TextInput declares a placeholder', () => {
    const offenders: string[] = [];
    for (const { file, source } of sources) {
      for (const tag of openingTags(source, 'TextInput')) {
        if (!tag.includes('placeholder=')) {
          offenders.push(`${file}: ${tag.slice(0, 90)}`);
        }
      }
    }
    assert.deepEqual(offenders, [], 'every TextInput must declare a placeholder');
  });

  it('7. every Modal isolates background content from screen readers', () => {
    const offenders: string[] = [];
    let modalCount = 0;
    for (const { file, source } of sources) {
      for (const tag of openingTags(source, 'Modal')) {
        modalCount += 1;
        if (!tag.includes('accessibilityViewIsModal')) {
          offenders.push(`${file}: ${tag.slice(0, 90)}`);
        }
      }
    }
    assert.ok(modalCount >= 2, 'expected at least two modal dialogs');
    assert.deepEqual(offenders, [], 'every Modal must set accessibilityViewIsModal');
  });

  it('8. dynamic status surfaces use polite live regions', () => {
    const combined = sources.map(({ source }) => source).join('\n');
    const liveCount = (combined.match(/accessibilityLiveRegion="polite"/g) ?? []).length;
    assert.ok(liveCount >= 8, `expected at least 8 polite live regions, found ${liveCount}`);
  });
});
