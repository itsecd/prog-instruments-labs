'''
Author: Deeshan Sharma
Date: July 7, 2020
Purpose: Copy of Banking System with all of the main available process with the record keeping Database of the users.
'''


import json
import logging
import logging.config
import sqlite3 as sq
from time import sleep
import datetime as dt


def setup_logging():
    with open("logging_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    logging.config.dictConfig(config)
    return logging.getLogger("BankApp")


logger = setup_logging()


class Bank():
    def __init__(self):
        try:
            self.conn = sq.connect("database.db")
            self.cur = self.conn.cursor()
            logger.info("Connected to SQLite database 'database.db'")
        except Exception:
            logger.critical("Failed to connect to SQLite database", exc_info=True)
            raise

        print("Main Menu")
        print("1. Withdrawl")
        print("2. Deposit")
        print("3. Balance Status")
        print("4. Open New Account")
        print("5. See Details")
        print("6. Update Details")
        print("7. Exit")

        while True:
            try:
                ch = int(input("Enter your choice = "))
            except ValueError:
                logger.warning("Non-numeric menu option entered")
                print("Please check your input...")
                continue

            if ch == 1:
                self.withdrawl()
            elif ch == 2:
                self.deposit()
            elif ch == 3:
                self.balStatus()
            elif ch == 4:
                self.newAcc()
            elif ch == 5:
                self.seeDetails()
            elif ch == 6:
                self.updateDetails()
            elif ch == 7:
                print("Thanks for using our service. Do come again.")
                self.cur.close()
                self.conn.close()
                logger.info("Database connection closed. Application stopped")
                sleep(1)
                exit()
            else:
                logger.warning("Invalid menu option selected: %s", ch)
                print("Please check your input...")

    def _authenticate(self, accNo):
        query = "select Account_no from Accounts where Account_No > 0"
        self.cur.execute(query)
        temp = self.cur.fetchall()
        data_accNo = [i[0] for i in temp]

        if accNo not in data_accNo:
            logger.warning("Account lookup failed: account_no=%s not found", accNo)
            print("No Record Found in Our Database. Please Try Again...!")
            return False

        counter = 0
        trails = 2
        pin = int(input("Enter your pin no = "))
        query = f"select Pin from Accounts where Account_no = {accNo}"
        self.cur.execute(query)
        data_pin = self.cur.fetchall()[0][0]

        while counter != 3:
            if data_pin == pin:
                logger.debug("Authentication successful for account_no=%s", accNo)
                return True
            else:
                logger.warning(
                    "Invalid PIN attempt for account_no=%s, remaining_attempts=%s",
                    accNo,
                    trails,
                )
                print("Incorrect Pin. Please Try again.")
                if trails > 0:
                    print(f"You got {trails} more incorrect trials left.")
                trails -= 1
                counter += 1
                if counter == 3:
                    logger.error(
                        "Authentication blocked for account_no=%s: maximum PIN attempts exceeded",
                        accNo,
                    )
                    print("Incorrect pin trials over please start over.")
                    return False
                pin = int(input("Enter your pin no = "))
        return False

    def withdrawl(self):
        try:
            accNo = int(input("Enter your Account no = "))
            if not self._authenticate(accNo):
                return

            withBal = int(input("Enter amount to withdraw = "))
            query = f"select Balance from Accounts where Account_no = {accNo}"
            self.cur.execute(query)
            accBal = self.cur.fetchall()[0][0]

            if withBal > accBal:
                logger.warning(
                    "Withdrawal rejected due to insufficient funds. account_no=%s, requested=%s, available=%s",
                    accNo,
                    withBal,
                    accBal,
                )
                print("You Have insufficient Balance in your account please try again...")
            else:
                accBal -= withBal
                query = f"update Accounts set Balance = {accBal} where Account_no = {accNo}"
                self.cur.execute(query)
                self.conn.commit()
                logger.info(
                    "Withdrawal successful. account_no=%s, amount=%s, remaining_balance=%s",
                    accNo,
                    withBal,
                    accBal,
                )
                print(f"Thanks for using our service. Remaining funds in your account = {accBal}")
        except ValueError:
            logger.error("Invalid numeric input during withdrawal", exc_info=True)
            print("Invalid input format.")
        except sq.Error:
            logger.exception("Database error during withdrawal")
            print("Database error occurred.")

    def deposit(self):
        try:
            accNo = int(input("Enter your Account no = "))
            if not self._authenticate(accNo):
                return

            depBal = int(input("Enter amount to deposit = "))
            query = f"select Balance from Accounts where Account_no = {accNo}"
            self.cur.execute(query)
            accBal = self.cur.fetchall()[0][0]
            accBal += depBal

            query = f"update Accounts set Balance = {accBal} where Account_no = {accNo}"
            self.cur.execute(query)
            self.conn.commit()
            logger.info(
                "Deposit successful. account_no=%s, amount=%s, updated_balance=%s",
                accNo,
                depBal,
                accBal,
            )
            print(f"Thanks for using our service. Your updated balance = {accBal}")
        except ValueError:
            logger.error("Invalid numeric input during deposit", exc_info=True)
            print("Invalid input format.")
        except sq.Error:
            logger.exception("Database error during deposit")
            print("Database error occurred.")

    def balStatus(self):
        try:
            accNo = int(input("Enter your Account no = "))
            if not self._authenticate(accNo):
                return

            query = f"select Balance from Accounts where Account_no = {accNo}"
            self.cur.execute(query)
            accBal = self.cur.fetchall()[0][0]
            logger.info("Balance checked. account_no=%s, balance=%s", accNo, accBal)
            print(f"Balance in your account = {accBal}")
            print("Thanks for using our service")
        except ValueError:
            logger.error("Invalid numeric input during balance check", exc_info=True)
            print("Invalid input format.")
        except sq.Error:
            logger.exception("Database error during balance check")
            print("Database error occurred.")

    def newAcc(self):
        try:
            name = input("Enter your name = ")
            gender = input("Enter your gender = ")
            y, m, d = input("Enter your dob (yyyy-mm-dd)= ").split("-")
            dob = dt.date(int(y), int(m), int(d))
            age = int(input("Enter your age = "))
            mob = int(input("Enter your mobile no = "))
            bal = int(input("Deposit your initial amount = "))
            pin = int(input("Please select any 4 digit numeric pin for your account = "))

            query = (
                f"insert into Accounts (Name, Gender, DOB, Age, Mobile_No, Balance, Pin) "
                f"values ('{name}', '{gender}', '{dob}', {age}, {mob}, {bal}, {pin});"
            )
            self.cur.execute(query)
            self.conn.commit()

            query = f"select Account_No from Accounts where Name = '{name}'"
            self.cur.execute(query)
            accno = self.cur.fetchall()[0][0]

            logger.info("New account created. account_no=%s, initial_balance=%s", accno, bal)
            print("Conguragtulations...!! Your account is successfully created.")
            print(
                f"Your account number is {accno}. Please remember this as it is very important "
                f"you will require it while doing any transaction."
            )
        except ValueError:
            logger.error("Invalid input format during account creation", exc_info=True)
            print("Invalid input format.")
        except sq.Error:
            logger.exception("Database error during account creation")
            print("Database error occurred.")

    def seeDetails(self):
        try:
            accNo = int(input("Enter your Account no = "))
            if not self._authenticate(accNo):
                return

            query = f"select * from Accounts where Account_no = {accNo}"
            cursor = self.cur.execute(query)
            accDetails = self.cur.fetchall()[0]
            names = [description[0] for description in cursor.description]

            logger.info("Account details viewed. account_no=%s", accNo)
            print("Your Details are as Follows\n")
            for i in range(8):
                print(f"{names[i]} = {accDetails[i]}")
            print("\nThanks for using our service")
        except ValueError:
            logger.error("Invalid numeric input during viewing details", exc_info=True)
            print("Invalid input format.")
        except sq.Error:
            logger.exception("Database error during viewing details")
            print("Database error occurred.")

    def updateDetails(self):
        try:
            accNo = int(input("Enter your Account no = "))
            if not self._authenticate(accNo):
                return

            query = f"select * from Accounts where Account_no = {accNo}"
            cursor = self.cur.execute(query)
            accDetails = self.cur.fetchall()[0]
            names = [description[0] for description in cursor.description]

            print("Your Details are as Follows\n")
            for i in range(8):
                print(f"{names[i]} = {accDetails[i]}")

            field = input("\nEnter name of the field you would like to update (Exactly Same & One at a time) = ")
            query = f"select typeof({field}) from Accounts where Account_no = {accNo};"
            t = self.cur.execute(query)
            Type = t.fetchall()[0][0]

            if Type == 'integer':
                value = int(input("Enter new value for the field = "))
            else:
                value = input("Enter new value for the field = ")

            query = f"update Accounts set {field} = {value} where Account_no = {accNo};"
            self.cur.execute(query)
            self.conn.commit()

            logger.info("Account details updated. account_no=%s, updated_field=%s", accNo, field)
            print("Record Successfully Updated..! New Details as follows:\n")

            query = f"select * from Accounts where Account_no = {accNo}"
            cursor = self.cur.execute(query)
            accDetails = self.cur.fetchall()[0]
            names = [description[0] for description in cursor.description]
            for i in range(8):
                print(f"{names[i]} = {accDetails[i]}")
            print("\nThanks for using our service\n")
        except ValueError:
            logger.error("Invalid input format during updating details", exc_info=True)
            print("Invalid input format.")
        except sq.Error:
            logger.exception("Database error during updating details")
            print("Database error occurred.")


if __name__ == "__main__":
    a = Bank()
