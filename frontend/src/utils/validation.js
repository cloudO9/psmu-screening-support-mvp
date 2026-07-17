import validationContract from "../data/validationContract.js";

const fieldRules = validationContract.fields;
const snsDayCodeToDays = validationContract.sns_day_code_to_days;
const snsHourCodeToHours = validationContract.sns_hour_code_to_hours;

function valueIsAllowed(fieldName, value) {
  const rule = fieldRules[fieldName];
  return rule.allowed_values.some((allowedValue) => Number(allowedValue) === Number(value));
}

export function deriveQuestionnaireValues(formValues) {
  const weeklyInternetTime =
    Number(formValues.weekday_internet_sum) * Number(formValues.weekday_internet_hours) +
    Number(formValues.weekend_internet_sum) * Number(formValues.weekend_internet_hours);

  const snsDays = Number(snsDayCodeToDays[String(formValues.sns_days_last_week)]);
  const snsHours = Number(snsHourCodeToHours[String(formValues.sns_hours_last_30_days)]);
  const weeklySnsTime = snsDays * snsHours;

  return {
    weekly_internet_time: weeklyInternetTime,
    internet_use: weeklyInternetTime > 0 ? 1 : 0,
    weekly_sns_time: weeklySnsTime,
    sns_use: weeklySnsTime > 0 ? 1 : 0
  };
}

export function validateQuestionnaireInputs(formValues) {
  for (const [fieldName, rule] of Object.entries(fieldRules)) {
    if (!rule.user_entered) {
      continue;
    }

    const value = formValues[fieldName];
    if (value === undefined || value === null || value === "") {
      return `${fieldName} is required.`;
    }

    if (typeof value !== "number" || !Number.isFinite(value)) {
      return `${fieldName} must be a valid number.`;
    }

    if (
      (rule.category === "integer_count" ||
        rule.category === "categorical_code" ||
        rule.category === "likert_code") &&
      !Number.isInteger(value)
    ) {
      return `${fieldName} must be a whole-number questionnaire value.`;
    }

    if (!valueIsAllowed(fieldName, value)) {
      return `${fieldName} must be one of: ${rule.allowed_values.join(", ")}.`;
    }
  }

  const noWeekdayDays = Number(formValues.weekday_internet_sum) === 0;
  const noWeekdayHours = Number(formValues.weekday_internet_hours) === 0;
  if (noWeekdayDays !== noWeekdayHours) {
    return "Monday to Thursday internet-use days and typical hours must both indicate no use, or both indicate some use.";
  }

  const noWeekendDays = Number(formValues.weekend_internet_sum) === 0;
  const noWeekendHours = Number(formValues.weekend_internet_hours) === 0;
  if (noWeekendDays !== noWeekendHours) {
    return "Friday to Sunday internet-use days and typical hours must both indicate no use, or both indicate some use.";
  }

  const noSnsDays = Number(formValues.sns_days_last_week) === 1;
  const noSnsHours = Number(formValues.sns_hours_last_30_days) === 1;
  if (noSnsDays !== noSnsHours) {
    return "Social media days and social media time must both be set to None, or both indicate some use.";
  }

  return "";
}

export function isQuestionnaireComplete(formValues) {
  return validateQuestionnaireInputs(formValues) === "";
}
