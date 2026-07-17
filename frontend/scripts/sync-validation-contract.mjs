import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptDirectory = path.dirname(fileURLToPath(import.meta.url));
const frontendDirectory = path.resolve(scriptDirectory, "..");
const projectDirectory = path.resolve(frontendDirectory, "..");
const sourcePath = path.join(projectDirectory, "config", "questionnaire_validation_contract.json");
const outputPath = path.join(frontendDirectory, "src", "data", "validationContract.js");

const contract = JSON.parse(fs.readFileSync(sourcePath, "utf8"));
const output = `const validationContract = ${JSON.stringify(contract, null, 2)};\n\nexport default validationContract;\n`;
fs.writeFileSync(outputPath, output, "utf8");
