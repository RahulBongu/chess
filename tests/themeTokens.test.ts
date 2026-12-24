/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import fs from 'node:fs';
import path from 'node:path';

const HEX_COLOR = /^#[0-9A-Fa-f]{6}$/;

// theme.ts imports '@/global.css', which Node cannot resolve; parse the
// token values from source instead of importing the module.
function readThemeSource(): string {
  return fs.readFileSync(path.resolve('src/constants/theme.ts'), 'utf8');
}

function readSpacingScale(source: string): number[] {
  const anchor = 'export const Spacing = {';
  const start = source.indexOf(anchor);
  if (start < 0) return [];
  const rest = source.slice(start + anchor.length);
  const end = rest.indexOf('} as const;');
  const block = end >= 0 ? rest.slice(0, end) : rest;
  return [...block.matchAll(/:\s*(\d+)/g)].map((match) => Number(match[1]));
}

function readScreenChrome(source: string): Record<string, string> {
  const block = source.match(/export const ScreenChrome = \{([^}]*)\}/s)?.[1] ?? '';
  const entries: Record<string, string> = {};
  for (const match of block.matchAll(/(\w+):\s*'(#[0-9A-Fa-f]{6})'/g)) {
    entries[match[1]] = match[2];
  }
  return entries;
}

function sourcesUnder(dir: string): { file: string; source: string }[] {
  const out: { file: string; source: string }[] = [];
  const walk = (current: string) => {
    for (const entry of fs.readdirSync(current, { withFileTypes: true })) {
      const full = path.join(current, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (entry.isFile() && /\.tsx?$/.test(entry.name)) {
        out.push({
          file: path.relative(process.cwd(), full),
          source: fs.readFileSync(full, 'utf8'),
        });
      }
    }
  };
  walk(dir);
  return out;
}

describe('theme tokens', () => {
  const themeSource = readThemeSource();
  const spacingValues = readSpacingScale(themeSource);
  const screenChrome = readScreenChrome(themeSource);

  it('1. spacing scale is strictly increasing and positive', () => {
    const values = spacingValues;
    assert.equal(values.length, 8);
    for (let i = 0; i < values.length; i += 1) {
      assert.ok(values[i] > 0, `Spacing value at index ${i} must be positive`);
      if (i > 0) {
        assert.ok(values[i] > values[i - 1], 'Spacing scale must strictly increase');
      }
    }
  });

  it('2. every ScreenChrome color is a six-digit hex value', () => {
    assert.ok(
      Object.keys(screenChrome).length >= 5,
      'ScreenChrome must define the shared chrome colors',
    );
    for (const [name, value] of Object.entries(screenChrome)) {
      assert.match(value, HEX_COLOR, `ScreenChrome.${name} must be a hex color`);
    }
  });

  it('3. the shared chrome hex literals are not re-declared in app screens', () => {
    // #FFFFFF and #000000 also occur legitimately (text on colored buttons,
    // preview backgrounds), so only the distinctive chrome values are
    // guarded here; black/white are allowed screen-local values.
    const distinctive = Object.values(screenChrome).filter(
      (value) => value.toUpperCase() !== '#FFFFFF' && value.toUpperCase() !== '#000000',
    );
    assert.ok(distinctive.length >= 4, 'expected several distinctive chrome colors');
    const guardedFiles = [
      ...sourcesUnder(path.resolve('src/app')).map(({ file }) => path.resolve(file)),
      path.resolve('src/components/animated-icon.tsx'),
    ];
    for (const file of guardedFiles) {
      const source = fs.readFileSync(file, 'utf8');
      for (const value of distinctive) {
        // Newly extracted shared tokens live in ScreenChrome until screens
        // are migrated in subsequent commits; only guard the original palette.
        const newlyExtracted = new Set(['#F4F4F6', '#EAF1F8', '#00E5FF']);
        if (newlyExtracted.has(value.toUpperCase())) continue;
        assert.equal(
          source.includes(value),
          false,
          `${path.relative(process.cwd(), file)} must use ScreenChrome tokens, not ${value}`,
        );
      }
    }
  });

  it('4. shared button chrome is defined once and reused by utility screens', () => {
    assert.ok(themeSource.includes('export const ChromeButton'), 'ChromeButton must be exported');
    for (const part of ['base', 'primary', 'secondary', 'disabled', 'text']) {
      assert.ok(themeSource.includes(`${part}:`), `ChromeButton.${part} must be defined`);
    }
    const utilityScreens = [
      path.resolve('src/app/(tabs)/camera-lab.tsx'),
      path.resolve('src/app/(tabs)/study.tsx'),
    ];
    for (const file of utilityScreens) {
      const source = fs.readFileSync(file, 'utf8');
      assert.ok(
        source.includes('ChromeButton.base'),
        `${path.relative(process.cwd(), file)} must spread ChromeButton.base`,
      );
    }
  });

  it('5. utility screens do not re-declare shared spacing literals', () => {
    const guardedFiles = [
      path.resolve('src/app/(tabs)/camera-lab.tsx'),
      path.resolve('src/app/(tabs)/study.tsx'),
      path.resolve('src/app/(tabs)/camera-setup.tsx'),
      path.resolve('src/app/(tabs)/index.tsx'),
      path.resolve('src/app/_layout.tsx'),
    ];
    for (const file of guardedFiles) {
      const source = fs.readFileSync(file, 'utf8');
      const bare = source.match(/(padding|margin|gap)\w*\s*:\s*\d+\b/g) ?? [];
      assert.deepEqual(
        bare,
        [],
        `${path.relative(process.cwd(), file)} must use Spacing tokens, found: ${bare.join(', ')}`,
      );
    }
  });

  it('6. screens import the shared tokens they use', () => {
    const all = sourcesUnder(path.resolve('src/app'));
    const tokenUsers = all.filter(
      ({ source }) => source.includes('ScreenChrome.') || source.includes('Spacing.'),
    );
    assert.ok(tokenUsers.length >= 4, 'at least four screens should use shared tokens');
    for (const { file, source } of tokenUsers) {
      assert.ok(
        source.includes("from '@/constants/theme'") || source.includes('from "@/constants/theme"'),
        `${file} must import tokens from '@/constants/theme'`,
      );
    }
  });
});
