# PSMU Screening-Support Frontend

This folder contains the React and Vite frontend for the non-diagnostic adolescent PSMU screening-support MVP.

## Scope

The form collects exactly 24 required questionnaire responses. It does not collect the four derived usage variables or any BSMAS target-defining fields.

All fields begin unanswered. Numeric fields are empty, dropdowns show `Select an option`, and the submit button remains disabled until the complete response passes frontend validation. Selecting `Enter another response` mounts a fresh unanswered questionnaire.

## Validation

The canonical validation contract is stored at:

```text
../config/questionnaire_validation_contract.json
```

The generated frontend copy is:

```text
src/data/validationContract.js
```

It is regenerated automatically before development, tests, linting and production builds.

Manual regeneration:

```bash
npm run sync:validation
```

The frontend validates exact questionnaire codes and the same internet-use and social-media consistency rules enforced by the backend. Backend validation remains authoritative because a direct API request can bypass the browser.

## API address

The current API base address is intentionally unchanged:

```text
http://127.0.0.1:8000
```

It is defined in `src/api/predict.js`.

## Setup

```bash
npm ci
npm run dev
```

## Verification

```bash
npm test
npm run lint
npm run build
```

The test suite covers the unanswered form, partial completion, valid completion, new-assessment reset, validation-contract alignment, internet-use consistency and plain-language mapping coverage for all 38 locked features.

## Result explanations

The result page translates every locked model feature into an understandable label, representation description and contribution explanation. SHAP values describe how the model score changed for the current response. They do not show cause or diagnosis.
