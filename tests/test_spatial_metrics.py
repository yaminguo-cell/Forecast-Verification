import numpy as np
import pytest
import xarray as xr
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity
from forecast_eval.spatial_metrics import (
    gradient_magnitude,mean_gradient_magnitude,gradient_rmse,spatial_ssim,
    gaussian_blur,gbe_calibration,invert_gbe,evaluate_spatial,
)


def textured_field():
    y,x=np.mgrid[:37,:72]
    return 3+np.sin(2*np.pi*x/18)+.7*np.cos(2*np.pi*y/16)+.2*np.sin(2*np.pi*x/6)


def test_sobel_and_constant():
    constant=np.full((37,72),5.)
    np.testing.assert_allclose(gradient_magnitude(constant),0)
    image=textured_field()
    cv2=pytest.importorskip('cv2')
    expected=np.hypot(cv2.Sobel(image,cv2.CV_64F,1,0,ksize=3),
                      cv2.Sobel(image,cv2.CV_64F,0,1,ksize=3))
    np.testing.assert_allclose(gradient_magnitude(image)[:,1:-1],expected[:,1:-1],atol=1e-12)
    assert gradient_rmse(image,image)==0


def test_ssim_identical_and_library_interior():
    a=textured_field();b=gaussian_blur(a,1.)
    assert spatial_ssim(a,a,5.)==pytest.approx(1.)
    support=np.zeros(a.shape,bool);support[3:-3,3:-3]=True
    expected=structural_similarity(a,b,data_range=5.,win_size=7,
        gaussian_weights=False,use_sample_covariance=True)
    assert spatial_ssim(a,b,5.,support=support)==pytest.approx(expected)


def test_longitude_roll_invariance():
    a=textured_field();b=gaussian_blur(a,1.)
    assert mean_gradient_magnitude(a)==pytest.approx(mean_gradient_magnitude(np.roll(a,19,axis=1)))
    assert spatial_ssim(a,b,5.)==pytest.approx(spatial_ssim(
        np.roll(a,19,axis=1),np.roll(b,19,axis=1),5.))


def test_gbe_recovers_known_blur_and_statuses():
    a=textured_field();sigmas=np.arange(0,5.01,.25)
    curve,support=gbe_calibration(a,sigmas)
    sigma,status=invert_gbe(sigmas,curve,mean_gradient_magnitude(gaussian_blur(a,2.),support))
    assert status==0 and sigma==pytest.approx(2.)
    assert invert_gbe(sigmas,curve,curve[0])==(0.,0)
    assert invert_gbe(sigmas,curve,2*curve[0])[1]==1
    assert invert_gbe(sigmas,curve,curve[-1]/2)[1]==2
    assert invert_gbe([0,1,2],[2,1,1.5],1.2)[1]==4
    assert invert_gbe([0,1,2],[0,0,0],0)[1]==5


def test_nan_support_does_not_invent_edges():
    a=np.ones((37,72));a[10,20]=np.nan
    grad=gradient_magnitude(a)
    np.testing.assert_allclose(grad[np.isfinite(grad)],0.)
    assert np.isnan(grad[9:12,19:22]).all()
    curve,support=gbe_calibration(a,[0,.25,.5])
    np.testing.assert_allclose(curve,0.)
    assert support.any() and not support[10,20]
    assert spatial_ssim(a,a,1.)==pytest.approx(1.)
    assert invert_gbe([0,1],[np.nan,np.nan],1)[1]==3


def test_member_vs_mean_field_and_netcdf(tmp_path):
    a=textured_field()
    fields=np.array([[a,2-a],[a,2-a]])
    lat=np.arange(-90,95,5);lon=np.arange(0,360,5)
    f=xr.DataArray(fields,dims=['year','M','lat','lon'],
                   coords={'year':[2001,2002],'M':[1,2],'lat':lat,'lon':lon})
    o=xr.DataArray(np.stack([a,a]),dims=['year','lat','lon'],
                   coords={'year':f.year,'lat':lat,'lon':lon})
    result=evaluate_spatial(f,o,data_range=5.,sigmas=np.arange(0,2.01,.25))
    np.testing.assert_allclose(result.grad_mag_mean,0.,atol=1e-12)
    assert (result.grad_mag_member>0).all()
    assert (result.valid_fraction_grad==1).all()
    result.to_netcdf(tmp_path/'result.nc')
    with xr.open_dataset(tmp_path/'result.nc') as saved:
        xr.testing.assert_allclose(saved.grad_mag_member,result.grad_mag_member)
    bad=o.assign_coords(year=[2002,2003])
    with pytest.raises(ValueError):evaluate_spatial(f,bad,5.,[0,1])
