import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import validationContract from "../src/data/validationContract.js";
import { createEmptyFormValues, defaultFormValues, questionSections } from "../src/data/questions.js";
import {
  deriveQuestionnaireValues,
  isQuestionnaireComplete,
  validateQuestionnaireInputs
} from "../src/utils/validation.js";
import { featureDescriptions } from "../src/utils/interpretation.js";

const testDirectory = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.resolve(testDirectory, "../..");
const canonicalPath = path.join(projectRoot, "config/questionnaire_validation_contract.json");
const featureListPath = path.join(
  projectRoot,
  "outputs/models/final_selected_model/final_selected_feature_list.csv"
);
const canonicalContract = JSON.parse(fs.readFileSync(canonicalPath, "utf8"));

function makeValidForm() {
  return {
    age: 16,
    gender: 1,
    weekday_internet_sum: 4,
    weekend_internet_sum: 3,
    weekday_internet_hours: 2.5,
    weekend_internet_hours: 4.5,
    sns_days_last_week: 8,
    sns_hours_last_30_days: 4,
    RSES1: 2,
    RSES2: 2,
    RSES3: 2,
    RSES4: 2,
    RSES5: 3,
    RSES6: 3,
    RSES7: 2,
    RSES8: 2,
    RSES9: 3,
    RSES10: 2,
    CESD1: 2,
    CESD2: 2,
    CESD3: 2,
    CESD4: 2,
    CESD5: 2,
    CESD6: 2
  };
}

test("generated frontend contract matches canonical contract", () => {
  assert.deepEqual(validationContract, canonicalContract);
});

test("questionnaire fields match all user-entered contract fields", () => {
  const questionNames = questionSections.flatMap((section) => section.questions.map((question) => question.name)).sort();
  const contractFields = Object.entries(validationContract.fields)
    .filter(([, rule]) => rule.user_entered)
    .map(([fieldName]) => fieldName)
    .sort();
  assert.deepEqual(questionNames, contractFields);
  assert.equal(questionNames.length, 24);
});

test("untouched form cannot be submitted", () => {
  assert.deepEqual(defaultFormValues, createEmptyFormValues());
  assert.equal(isQuestionnaireComplete(createEmptyFormValues()), false);
  assert.match(validateQuestionnaireInputs(createEmptyFormValues()), /is required/);
});

test("partially completed form cannot be submitted", () => {
  const values = createEmptyFormValues();
  values.age = 16;
  values.gender = 1;
  assert.equal(isQuestionnaireComplete(values), false);
  assert.match(validateQuestionnaireInputs(values), /is required/);
});

test("fully completed valid form can be submitted", () => {
  assert.equal(validateQuestionnaireInputs(makeValidForm()), "");
  assert.equal(isQuestionnaireComplete(makeValidForm()), true);
});

test("starting a new assessment creates a fresh unanswered form", () => {
  const previous = makeValidForm();
  const reset = createEmptyFormValues();
  assert.equal(isQuestionnaireComplete(previous), true);
  assert.equal(isQuestionnaireComplete(reset), false);
  assert.ok(Object.values(reset).every((value) => value === ""));
  assert.notEqual(reset, createEmptyFormValues());
});

test("select controls contain a disabled placeholder", () => {
  const component = fs.readFileSync(path.join(projectRoot, "frontend/src/components/QuestionField.jsx"), "utf8");
  assert.match(component, /Select an option/);
  assert.match(component, /<option value="" disabled>/);
});

test("derived values reproduce the modelling formulas", () => {
  assert.deepEqual(deriveQuestionnaireValues(makeValidForm()), {
    weekly_internet_time: 23.5,
    internet_use: 1,
    weekly_sns_time: 17.5,
    sns_use: 1
  });
});

test("frontend accepts zero internet days with zero hours", () => {
  const values = makeValidForm();
  Object.assign(values, {
    weekday_internet_sum: 0,
    weekend_internet_sum: 0,
    weekday_internet_hours: 0,
    weekend_internet_hours: 0
  });
  assert.equal(validateQuestionnaireInputs(values), "");
});

test("frontend rejects zero internet days with positive hours", () => {
  const values = makeValidForm();
  Object.assign(values, { weekday_internet_sum: 0, weekday_internet_hours: 2.5 });
  assert.match(validateQuestionnaireInputs(values), /Monday to Thursday/);
});

test("frontend rejects positive internet days with zero hours", () => {
  const values = makeValidForm();
  Object.assign(values, { weekend_internet_sum: 2, weekend_internet_hours: 0 });
  assert.match(validateQuestionnaireInputs(values), /Friday to Sunday/);
});

test("frontend accepts positive weekday use only", () => {
  const values = makeValidForm();
  Object.assign(values, {
    weekday_internet_sum: 3,
    weekday_internet_hours: 1,
    weekend_internet_sum: 0,
    weekend_internet_hours: 0
  });
  assert.equal(validateQuestionnaireInputs(values), "");
});

test("frontend accepts positive weekend use only", () => {
  const values = makeValidForm();
  Object.assign(values, {
    weekday_internet_sum: 0,
    weekday_internet_hours: 0,
    weekend_internet_sum: 2,
    weekend_internet_hours: 2.5
  });
  assert.equal(validateQuestionnaireInputs(values), "");
});

test("frontend accepts valid mixed weekday and weekend use", () => {
  assert.equal(validateQuestionnaireInputs(makeValidForm()), "");
});

test("frontend rejects an unsupported coded value", () => {
  const values = makeValidForm();
  values.weekday_internet_hours = 3.7;
  assert.match(validateQuestionnaireInputs(values), /weekday_internet_hours must be one of/);
});

test("frontend rejects mismatched social media none responses", () => {
  const values = makeValidForm();
  values.sns_days_last_week = 1;
  values.sns_hours_last_30_days = 2;
  assert.match(validateQuestionnaireInputs(values), /must both be set to None/);
});

test("frontend does not expose derived fields as user questions", () => {
  const questionNames = new Set(questionSections.flatMap((section) => section.questions.map((question) => question.name)));
  for (const fieldName of ["weekly_internet_time", "internet_use", "weekly_sns_time", "sns_use"]) {
    assert.equal(questionNames.has(fieldName), false);
  }
});

test("question controls use the contract value sets", () => {
  for (const question of questionSections.flatMap((section) => section.questions)) {
    const rule = validationContract.fields[question.name];
    if (question.type === "select") {
      assert.deepEqual(question.options.map((option) => option.value), rule.allowed_values);
    } else {
      assert.equal(question.min, Math.min(...rule.allowed_values));
      assert.equal(question.max, Math.max(...rule.allowed_values));
    }
  }
});

test("all 38 locked model features have complete plain-language mappings", () => {
  const rows = fs.readFileSync(featureListPath, "utf8").trim().split(/\r?\n/);
  const header = rows.shift().split(",");
  const featureIndex = header.indexOf("feature_name") >= 0 ? header.indexOf("feature_name") : header.indexOf("feature");
  const lockedFeatures = rows.map((row) => row.split(",")[featureIndex]);
  assert.equal(lockedFeatures.length, 38);
  assert.deepEqual(Object.keys(featureDescriptions).sort(), lockedFeatures.sort());
  for (const featureName of lockedFeatures) {
    const item = featureDescriptions[featureName];
    assert.ok(item.label && item.group && item.meaning && item.contributionMeaning);
    assert.notEqual(item.label, featureName);
  }
});
