// Writes tokens.css from tokens.json. Run it after changing the JSON; a test fails if the two disagree.
import { writeFile } from "node:fs/promises";

import tokens from "../tokens.json" with { type: "json" };
import { tokensCss } from "./css.ts";

await writeFile(new URL("../tokens.css", import.meta.url), tokensCss(tokens));
