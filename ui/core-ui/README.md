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

The packaged app is served from `app://core`. The backend refuses that origin
by default, so start it with `app://core` added to `CORE_ALLOWED_ORIGINS`:

```
CORE_ALLOWED_ORIGINS=http://localhost:4200,http://localhost:8001,http://127.0.0.1:4200,app://core
```

## Electron shell rules

`main.js` keeps the window on the app, sends http/https links to the system
browser, and denies every permission except writing to the clipboard. The
decisions are in `shell-policy.js`, tested by `shell-policy.spec.ts`. Run
`npx playwright test electron-shell` to check the real shell. It isn't part of CI.

# TODO: Fill this out with correct information and structure of directory
