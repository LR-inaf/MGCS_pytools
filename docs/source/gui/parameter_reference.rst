.. _gui-parameter-reference:

Parameter reference
===================

Every parameter of the two workflows, as shown in the GUI. The photometric membership
parameters are those of :class:`~mgcs_pytools.statistical_membership.PhotometricConfig`, as
shown in the GUI and accepted by
:func:`~mgcs_pytools.statistical_membership.compute_statistical_membership`. The texts are
generated from the configuration itself and are the same as the GUI tooltips. The dotted
names are those of the ``.mgcs.json`` sessions and of
:meth:`~mgcs_pytools.statistical_membership.PhotometricConfig.from_dict`.

"Default" is the value of a new :class:`~mgcs_pytools.statistical_membership.PhotometricConfig`;
"GUI default" the value of
:meth:`~mgcs_pytools.statistical_membership.PhotometricConfig.recommended`, used by new GUI
sessions, when it differs.

Photometric membership
======================

.. mgcs-parameter-reference::

Proper-motion membership
========================

The settings of :class:`~mgcs_pytools.mcmc.MixtureConfig`: components of the Gaussian
mixture, columns of the diagram and sampler.

.. mgcs-mixture-reference::
