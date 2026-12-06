"""Regression tests for scheduling limits, urgency, reviews and Excel export."""
import unittest
from datetime import date, timedelta
from io import BytesIO
from openpyxl import load_workbook
from study_scheduler import build_schedule, export_excel

class PlannerTests(unittest.TestCase):
    def task(self, hours, days, difficulty=5, name="Math"):
        return {"id": name, "name": name, "subject": name,
                "hours": hours, "difficulty": difficulty,
                "deadline": (date(2026, 12, 6) + timedelta(days=days)).isoformat()}

    def test_no_unapproved_overload(self):
        df, missing, info = build_schedule([self.task(10, 2)], 1, 3,
            today=date(2026, 12, 6), return_details=True)
        self.assertTrue(missing)
        self.assertTrue(info["recommendations"])
        self.assertLessEqual(df.groupby("Дата")["Часов"].sum().max(), 1.00001)

    def test_opt_in_intensive(self):
        df, missing, info = build_schedule([self.task(10, 2)], 1, 3,
            today=date(2026, 12, 6), allow_overload=True, return_details=True)
        self.assertFalse(missing)
        self.assertGreater(info["daily_limit"], 1)
        self.assertLessEqual(df.groupby("Дата")["Часов"].sum().max(), info["daily_limit"] + .00001)

    def test_review_and_russian_weekdays(self):
        df, _, _ = build_schedule([self.task(1, 20)], 2, 21,
            today=date(2026, 12, 6), return_details=True)
        self.assertIn("🔁 Повторение", set(df["Статус"]))
        self.assertNotIn("Monday", set(df["День"]))
        book = load_workbook(BytesIO(export_excel(df)))
        self.assertEqual(book.active["A1"].value, "МОЙ УЧЕБНЫЙ ПЛАН")

if __name__ == "__main__":
    unittest.main()
