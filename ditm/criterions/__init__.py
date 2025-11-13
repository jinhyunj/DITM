from ditm.criterions.AdaTripLoss import AdaTripLoss



def get_criterion(
    name,
    max_violation=False,
    tau=5.5, w_order=0.07,
    **kwargs
):

    if name == 'ditm':
        return AdaTripLoss(
            tau=tau,
            w_order=w_order,
            max_violation=max_violation,
            )
    
    else:
        raise ValueError(name)
