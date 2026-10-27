/**
 * End-to-end smoke test (spec §7): sample dataset -> Overview -> run a free analysis
 * -> chat turn with a tool call -> Agent feed card. The API runs with EDA_FAKE_LLM=1,
 * so the "model" is the scripted fake that calls `missingness_report` and answers.
 */
import { expect, test } from "@playwright/test"

test("sample dataset, analysis run, chat turn and agent feed", async ({ page }) => {
  await page.goto("/")

  await page.getByRole("button", { name: "Try a sample dataset" }).click()
  await expect(page.getByText("5,000").first()).toBeVisible()

  await page.getByRole("tab", { name: "Analyses" }).click()
  await expect(page.getByRole("checkbox", { name: "Missingness report" })).toBeChecked()
  await page.getByRole("button", { name: "Run selected" }).click()
  await expect(page.getByRole("heading", { name: "Missingness report" })).toBeVisible()

  const composer = page.getByRole("textbox", { name: "Message" })
  await composer.fill("hi")
  await composer.press("Enter")
  await expect(page.getByRole("button", { name: /missingness_report/ })).toBeVisible()
  await expect(page.getByText("The column with the most missing values", { exact: false })).toBeVisible()

  await page.getByRole("tab", { name: /Agent feed/ }).click()
  await expect(page.getByRole("heading", { name: "Missingness report" })).toHaveCount(1)
})
