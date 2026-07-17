import validationContract from "./validationContract.js";

const buildOptions = (values, labels) => values.map((value, index) => ({
  value,
  label: labels[index]
}));

const agreementOptions = buildOptions(
  validationContract.fields.RSES1.allowed_values,
  ["Strongly agree", "Agree", "Disagree", "Strongly disagree"]
);

const frequencyOptions = buildOptions(
  validationContract.fields.CESD1.allowed_values,
  [
    "Rarely or none of the time",
    "Some or a little of the time",
    "Occasionally or a moderate amount of time",
    "All of the time"
  ]
);

const internetHourOptions = buildOptions(
  validationContract.internet_hour_values,
  ["None", "About half an hour", "About 1 hour", "About 2 to 3 hours", "About 4 to 5 hours", "6 hours or more"]
);

const socialMediaDaysOptions = buildOptions(
  validationContract.fields.sns_days_last_week.allowed_values,
  ["None", "1 day", "2 days", "3 days", "4 days", "5 days", "6 days", "7 days"]
);

const socialMediaTimeOptions = buildOptions(
  validationContract.fields.sns_hours_last_30_days.allowed_values,
  ["None", "About half an hour", "About 1 hour", "About 2 to 3 hours", "About 4 to 5 hours", "6 hours or more"]
);

const genderOptions = buildOptions(
  validationContract.fields.gender.allowed_values,
  ["Male", "Female"]
);

export const questionSections = [
  {
    title: "About you",
    description: "These questions help the tool understand basic context. There are no right or wrong answers.",
    questions: [
      {
        name: "age",
        label: "How old are you?",
        type: "number",
        min: validationContract.age_scope.allowed_values[0],
        max: validationContract.age_scope.allowed_values.at(-1),
        step: 1,
        helper: "Enter your age in years."
      },
      {
        name: "gender",
        label: "Gender",
        type: "select",
        options: genderOptions,
        helper: "This follows the coding used in the original research dataset."
      }
    ]
  },
  {
    title: "General internet use",
    description: "Think about a normal recent week. The weekly general-internet value is calculated automatically from the day counts and typical-hour categories, using the same formula as the modelling dataset.",
    questions: [
      {
        name: "weekday_internet_sum",
        label: "On how many days from Monday to Thursday did you use the internet?",
        type: "number",
        min: validationContract.fields.weekday_internet_sum.allowed_values[0],
        max: validationContract.fields.weekday_internet_sum.allowed_values.at(-1),
        step: 1,
        helper: "Count Monday to Thursday only to match the source questionnaire grouping. Enter a whole number from 0 to 4."
      },
      {
        name: "weekend_internet_sum",
        label: "On how many days from Friday to Sunday did you use the internet?",
        type: "number",
        min: validationContract.fields.weekend_internet_sum.allowed_values[0],
        max: validationContract.fields.weekend_internet_sum.allowed_values.at(-1),
        step: 1,
        helper: "Count Friday to Sunday to match the source questionnaire grouping. Enter a whole number from 0 to 3."
      },
      {
        name: "weekday_internet_hours",
        label: "On a typical Monday to Thursday day, about how long do you use the internet?",
        type: "select",
        options: internetHourOptions,
        helper: "Choose the closest answer. It does not need to be exact."
      },
      {
        name: "weekend_internet_hours",
        label: "On a typical Friday to Sunday day, about how long do you use the internet?",
        type: "select",
        options: internetHourOptions,
        helper: "Choose the closest answer based on a normal weekend day."
      },
    ]
  },
  {
    title: "Social media use",
    description: "This section is only about social media or social networking apps. Weekly social media time is calculated automatically from the coded day and time responses, using the same formula as the modelling dataset.",
    questions: [
      {
        name: "sns_days_last_week",
        label: "In the past week, on how many days did you use social media?",
        type: "select",
        options: socialMediaDaysOptions,
        helper: "Choose the closest answer."
      },
      {
        name: "sns_hours_last_30_days",
        label: "In the last 30 days, about how long did you usually spend on social media on a day you used it?",
        type: "select",
        options: socialMediaTimeOptions,
        helper: "Choose the closest answer. This follows the original dataset categories."
      },
    ]
  },
  {
    title: "How you feel about yourself",
    description: "These statements ask about self-esteem. Answer what feels closest to you. Your answers are not judged.",
    questions: [
      {
        name: "RSES1",
        label: "On the whole, I am satisfied with myself.",
        type: "select",
        options: agreementOptions,
        helper: "Choose the option that feels closest to your answer."
      },
      {
        name: "RSES2",
        label: "At times I think I am no good at all.",
        type: "select",
        options: agreementOptions,
        helper: "Choose the option that feels closest to your answer."
      },
      {
        name: "RSES3",
        label: "I feel that I have a number of good qualities.",
        type: "select",
        options: agreementOptions,
        helper: "Choose the option that feels closest to your answer."
      },
      {
        name: "RSES4",
        label: "I am able to do things as well as most other people.",
        type: "select",
        options: agreementOptions,
        helper: "Choose the option that feels closest to your answer."
      },
      {
        name: "RSES5",
        label: "I feel I do not have much to be proud of.",
        type: "select",
        options: agreementOptions,
        helper: "Choose the option that feels closest to your answer."
      },
      {
        name: "RSES6",
        label: "I certainly feel useless at times.",
        type: "select",
        options: agreementOptions,
        helper: "Choose the option that feels closest to your answer."
      },
      {
        name: "RSES7",
        label: "I feel that I am a person of worth, at least equal with others.",
        type: "select",
        options: agreementOptions,
        helper: "Choose the option that feels closest to your answer."
      },
      {
        name: "RSES8",
        label: "I wish I could have more respect for myself.",
        type: "select",
        options: agreementOptions,
        helper: "Choose the option that feels closest to your answer."
      },
      {
        name: "RSES9",
        label: "All in all, I am inclined to feel that I am a failure.",
        type: "select",
        options: agreementOptions,
        helper: "Choose the option that feels closest to your answer."
      },
      {
        name: "RSES10",
        label: "I take a positive attitude toward myself.",
        type: "select",
        options: agreementOptions,
        helper: "Choose the option that feels closest to your answer."
      }
    ]
  },
  {
    title: "How you have been feeling recently",
    description: "These questions ask about recent feelings and energy. Answer based on what has been closest to your experience.",
    questions: [
      {
        name: "CESD1",
        label: "I did not feel like eating. My appetite was poor.",
        type: "select",
        options: frequencyOptions,
        helper: "Choose how often this was true for you."
      },
      {
        name: "CESD2",
        label: "I had trouble keeping my mind on what I was doing.",
        type: "select",
        options: frequencyOptions,
        helper: "Choose how often this was true for you."
      },
      {
        name: "CESD3",
        label: "I felt depressed.",
        type: "select",
        options: frequencyOptions,
        helper: "Choose how often this was true for you."
      },
      {
        name: "CESD4",
        label: "I felt that everything I did was an effort.",
        type: "select",
        options: frequencyOptions,
        helper: "Choose how often this was true for you."
      },
      {
        name: "CESD5",
        label: "I felt sad.",
        type: "select",
        options: frequencyOptions,
        helper: "Choose how often this was true for you."
      },
      {
        name: "CESD6",
        label: "I could not get going.",
        type: "select",
        options: frequencyOptions,
        helper: "Choose how often this was true for you."
      }
    ]
  }
];

const userEnteredFieldNames = Object.entries(validationContract.fields)
  .filter(([, rule]) => rule.user_entered)
  .map(([fieldName]) => fieldName);

export function createEmptyFormValues() {
  return Object.fromEntries(userEnteredFieldNames.map((fieldName) => [fieldName, ""]));
}

export const defaultFormValues = createEmptyFormValues();
