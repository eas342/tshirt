Photometry Parameters File
---------------------------
Create a photometry parameters file like the example on the :doc:`Example Photometric Parameters Page <example_phot_param_file>`.
You will need to specify a list of files, source name and a list of source coordinates in pixels [x,y].
The first source should be the target and the rest will be reference stars.
The ``jdRef`` parameter specifies a reference epoch for time series plots.

Source Aperture Photometry Geometry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Specify the aperture geometry, aperture sizes, and the box finding size for locating sources. The options for geometry `srcGeometry` are "Circular", "Rectangular", and "CircularAnnulus". If using ``CircularAnnulus``, the inner and outer radii are set by the ``srcStart`` and the ``srcEnd`` keywords while ignoring ``apRadius``,  ``apHeight`` and ``apWidth``. If using ``Rectangular``, the ``apHeight`` and ``apWidth`` keywords are used to define the source aperture size while ignoring ``apRadius``,  ``srcStart`` and ``srcEnd``. 

Background Aperture Photometry Geometry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Specify the background aperture geometry (:code:`bkgGeometry`). You can use either ``CircularAnnulus`` or ``Rectangle``. If using ``CircularAnnulus``, the inner and outer radii are set by the ``backStart`` and the ``backEnd`` keywords, while ignoring ``backHeight`` and ``backWidth``. If using ``Rectangular``, the ``backHeight`` and ``backWidth`` keywords are used to define the background aperture size. Regardless of the geometry, the background aperture is always centered relative to the source aperture. The offset between background aperture and the source aperture is set by ``backOffset``, which is a 2 element list in the form of [DX, DY], where DX and DY are the offset in number of pixels.


Background Subtraction Methods
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Specify the background method (:code:`bkgMethod`). The options are
   - "mean" (default). This calculates the mean background value per pixel and subtracts this from all source pixels
   - "median". This calculates the median background value value per pixel and subtracts this from all source pixels
   - "robust mean". This calculates the robust mean background value value per pixel and subtracts this from all source pixels.
   - "colrow". This calculates a column-by-colum and/or row-by-row fit to the background. The parameters are similar to the :doc:`Spec Background Parameters </spec_pipeline/parameter_file>`. Specify the :code:`bkgOrderX`, :code:`bkgOrderY` for the polynomial orders of the fits. For example :code:`bkgOrderX: 1` for a linear fit. The order and which directions to be specified are in the :code:`backsub_directions` parameter. To do :code:`backsub_directions: ['Y','X']` would do the Y direction (column-by-column) first and then the X direction (row-by-row). :code:`backsub_directions: ['X']` would only do row-by-row subtraction.
   - "rowAmp". This is a somewhat JWST-specific code that will do row-by-row subtraction of the whole array (masking out sources) but treats each column individually. The sources are masked by making all pixels with a circle with radius :code:`backStart` from the source Nan and then using :code:`numpy.nanmedian()` to calculate the median of each row within a given amplifier. Mileage may vary if sources extend over an entire amplifier (512 pixels for JWST Stripe mode, also called 4 output amplifier mode).

Centroid Method
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The `centroidMethod` parameter specifies the method used to calculate the centroid of the source in the photometry pipeline. This is an important step in determining the precise location of the source in the image. The following options are available:
- **`2D Gaussian`**: Fits a two-dimensional Gaussian function to the source to determine the centroid. 
- **`1D Gaussian`**: Fits a one-dimensional Gaussian function along each axis separately to determine the centroid.
- **`COM`**: Uses the center of mass (COM) method to calculate the centroid. 
- **`quadratic`**: Fits a quadratic function to the source to determine the centroid.
See the `photutils documentation on centroids <https://photutils.readthedocs.io/en/stable/reference/centroids_api.html>`_ for more details on these methods.
#### Default Value
The default value for `centroidMethod` is `'2D Gaussian'`.
#### Example Usage
To specify the centroid method in the parameter file or dictionary:


Fixed Aperture Sizes
~~~~~~~~~~~~~~~~~~~~~~~
For the circular aperture, ``apRadius`` gives the source radius, and ``backStart`` and ``backEnd`` give the inner and outer radii of the background annulus. For a rectangular aperture, the ``apHeight`` and ``apWidth`` describe the height and width of the source, and ``backHeight`` and ``backWidth`` describe the height and width of the background. These units are in pixels.

Scaled Aperture Sizes
~~~~~~~~~~~~~~~~~~~~~~
The apertures can be fixed for all images or be scaled with the FWHM using either ``scaleAperture: True`` or ``scaleAperture: False``. If true, specify the scaling factor. The source aperture will be the FWHM multiplied by the scaling factor 

.. math::

   r_src = FWHM * apScale.

The background start will be calculated as 

.. math::

   r_in = backStart - apRadius + r_src.
   
The background end will be calculated as

.. math::

   r_out = backEnd - backStart + r_in

where the ``apScale``, ``backStart``, ``apRadius`` and ``backEnd`` keywords are specified in the parameter file.
You can also specify an ``apRange`` parameter which sets the minimum and maximum allowed FWHM. This adds some robustness in the case the FWHM found is wacky - for example if clouds go over.


Timing Method
~~~~~~~~~~~~~
The photometry and spectroscopy pipelines normally use the observation date
in the FITS header. Set ``dateKeyword`` to specify the date keyword. The default
is ``DATE-OBS``. For a two-part date, the time comes from ``TIME-OBS``.

To use the measured JWST integration midpoint, add this line to the parameter
file::

   timingMethod: INT_TIMES

This reads ``int_mid_MJD_UTC`` from the ``INT_TIMES`` extension and writes the
time in Julian days (UTC). It does not apply a barycentric correction or add
another frame or exposure offset.

* For a split image, keep the ``INT_TIMES`` extension and set ``ON_NINT`` to
  the one-based ``integration_number`` of the image.
* For a cube, set ``isCube: True`` and select the zero-based ``cubePlane``.
  For example, plane 1 of a segment with ``INTSTART = 9`` selects integration 10.
  The table can cover the whole exposure or just the segment.
* A single integration can also be identified by matching ``INTSTART`` and
  ``INTEND``, or by a one-row table when no integration range is given.

Missing, ambiguous or invalid midpoints raise an error. For files without a
table, keep using ``timingMethod: JWSTint`` to estimate the time from ``ON_NINT``,
``TFRAME`` and ``INTTIME`` (or ``EFFINTTM``). Use ``timingMethod: JWSTseg`` for an
estimate based on the mean of ``INTSTART`` and ``INTEND``.

Star Positions
~~~~~~~~~~~~~~~~

:code`refStarPos` [[X1,Y1],[X2,Y2]]. A list of star positions will be found in pixels from . This will be the starting guess if centroiding is being used.
The first position will be the target star, and the remaining positions will be assumed to be reference stars.
:code:`skyPositions`. Positions on the Sky in RA degrees, DEC degrees. If None, it will be ignored

downselectImgWithCoord
~~~~~~~~~~~~~~~~~~~~~~~
If True, down-select only images where the source is present and ignore ones where the source is missing
