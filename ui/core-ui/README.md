# CORE UI

This project was generated using [Angular CLI](https://github.com/angular/angular-cli) version 19.1.7.

## Running the Electron App (Development)

To start the Electron app locally and see the Angular application in a native window, run:

```
npm run start
```

Electron downloads its binary the first time it runs, not during `npm install`.

## Packaging

`npm run build` writes the installer to `electron-dist/`. To build only the
unpacked app, run `npm run build:electron` and then
`npx electron-builder --dir --publish never`.

The packaged app is served from `app://core`, which the backend allows by
default. If you set `CORE_ALLOWED_ORIGINS`, include `app://core` in it. The app
asks for the backend's API key the first time it opens.

## Electron shell rules

`main.js` keeps the window on the app, sends http/https links to the system
browser, and denies every permission except writing to the clipboard. The
decisions are in `shell-policy.js`, tested by `shell-policy.spec.ts`. Run
`npx playwright test electron-shell` to check the real shell. It isn't part of CI.

# TODO: Fill this out with correct information and structure of directory
