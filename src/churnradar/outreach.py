PLAYBOOK = {
    "cat__Contract_Month-to-month": "offer a discount for moving to an annual plan",
    "cat__TechSupport_No": "offer a free month of premium support",
    "cat__OnlineSecurity_No": "offer a complimentary security add-on trial",
    "cat__InternetService_Fiber optic": "check service quality and offer a speed or price review",
    "cat__PaymentMethod_Electronic check": "suggest autopay with a small credit",
    "num__MonthlyCharges": "review the plan and propose a better-fit price tier",
    "num__tenure": "send a first-90-days onboarding check-in",
}

DEFAULT_ACTION = "reach out with a personal check-in"


def action_for(driver):
    return PLAYBOOK.get(driver, DEFAULT_ACTION)


def draft_message(customer_id, drivers):
    action = action_for(drivers[0]) if drivers else DEFAULT_ACTION
    return f"Customer {customer_id}: {action}."
