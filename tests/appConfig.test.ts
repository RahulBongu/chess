/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import fs from 'node:fs';
import path from 'node:path';

type ExpoConfig = {
  name?: string;
  slug?: string;
  description?: string;
  scheme?: string;
  icon?: string;
  ios?: {
    bundleIdentifier?: string;
    backgroundColor?: string;
  };
  primaryColor?: string;
  android?: {
    package?: string;
    adaptiveIcon?: {
      foregroundImage?: string;
      backgroundImage?: string;
      monochromeImage?: string;
    };
  };
  web?: {
    favicon?: string;
    description?: string;
    lang?: string;
    themeColor?: string;
    backgroundColor?: string;
    display?: string;
    shortName?: string;
  };
  plugins?: Array<string | [string, Record<string, unknown>]>;
};

function readJson<T>(relativePath: string): T {
  return JSON.parse(fs.readFileSync(path.resolve(relativePath), 'utf8')) as T;
}

function assertAssetExists(relativePath: string | undefined, label: string) {
  assert.ok(relativePath, `${label} must be configured`);
  const absolute = path.resolve(relativePath!.replace(/^\.\//, ''));
  assert.equal(fs.existsSync(absolute), true, `${label} must exist: ${relativePath}`);
}

describe('app and EAS configuration invariants', () => {
  const appJson = readJson<{ expo: ExpoConfig }>('app.json');
  const expo = appJson.expo;

  it('1. display name, slug, and scheme are stable product identifiers', () => {
    assert.equal(expo.name, 'AI Chess Navigator');
    assert.equal(expo.slug, 'ai-chess-navigator');
    assert.equal(expo.scheme, 'aichessnavigator');
    assert.ok(expo.description && expo.description.length > 0, 'app description must be set');
    assert.ok(expo.android?.package?.includes('.'), 'Android package id must be configured');
    assert.match(
      expo.primaryColor ?? '',
      /^#[0-9A-Fa-f]{6}$/,
      'primaryColor must be a six-digit hex color',
    );
    assert.equal(
      expo.primaryColor,
      expo.web?.themeColor,
      'primaryColor must match the brand primary',
    );
    assert.equal(
      expo.ios?.bundleIdentifier,
      expo.android?.package,
      'iOS bundle identifier must mirror the Android package id',
    );
    assert.equal(expo.web?.lang, 'en', 'web language must be declared');
    assert.match(
      expo.web?.themeColor ?? '',
      /^#[0-9A-Fa-f]{6}$/,
      'web themeColor must be a six-digit hex color',
    );
    assert.match(
      expo.web?.backgroundColor ?? '',
      /^#[0-9A-Fa-f]{6}$/,
      'web backgroundColor must be a six-digit hex color',
    );
    assert.equal(
      expo.web?.backgroundColor,
      expo.web?.themeColor,
      'web backgroundColor must match themeColor',
    );
    assert.equal(expo.web?.display, 'standalone', 'web PWA display mode must be standalone');
    assert.equal(
      expo.web?.description,
      expo.description,
      'web PWA description must match the app description',
    );
    assert.match(
      expo.ios?.backgroundColor ?? '',
      /^#[0-9A-Fa-f]{6}$/,
      'iOS backgroundColor must be a six-digit hex color',
    );
  });

  it('2. every configured icon and splash asset exists on disk', () => {
    assertAssetExists(expo.icon, 'app icon');
    assertAssetExists(expo.android?.adaptiveIcon?.foregroundImage, 'adaptive icon foreground');
    assertAssetExists(expo.android?.adaptiveIcon?.backgroundImage, 'adaptive icon background');
    assertAssetExists(expo.android?.adaptiveIcon?.monochromeImage, 'adaptive icon monochrome');
    assertAssetExists(expo.web?.favicon, 'web favicon');

    const splashPlugin = (expo.plugins ?? []).find(
      (plugin): plugin is [string, Record<string, unknown>] =>
        Array.isArray(plugin) && plugin[0] === 'expo-splash-screen',
    );
    assert.ok(splashPlugin, 'expo-splash-screen config plugin must be present');
    const splash = splashPlugin[1];
    assertAssetExists(splash.image as string, 'splash image');
    const dark = splash.dark as { image?: string; backgroundColor?: string } | undefined;
    assert.ok(dark?.image, 'dark splash image must be configured');
    assertAssetExists(dark!.image, 'dark splash image');

    const splashBackground = splash.backgroundColor as string;
    assert.ok(dark?.backgroundColor, 'dark splash background must be configured');
    assert.notEqual(
      dark!.backgroundColor,
      splashBackground,
      'dark splash background must differ from the light splash background',
    );
  });

  it('3. web short name respects the 12-character PWA limit', () => {
    assert.ok(expo.web?.shortName, 'web.shortName must be set');
    assert.ok(
      expo.web!.shortName!.length <= 12,
      `web.shortName must be at most 12 characters, got ${expo.web!.shortName!.length}`,
    );
  });

  it('4. EAS defines development, preview APK, and production bundle profiles', () => {
    const eas = readJson<{
      build?: Record<
        string,
        { android?: { buildType?: string }; distribution?: string }
      >;
    }>('eas.json');
    assert.ok(eas.build?.development, 'development build profile must exist');
    assert.equal(eas.build.preview?.android?.buildType, 'apk');
    assert.equal(eas.build.production?.android?.buildType, 'app-bundle');
  });
});
