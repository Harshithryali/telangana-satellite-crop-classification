
// ============================================================
// SENTINEL-2 TEMPORAL FEATURE EXTRACTION
// Telangana Balanced 140 Farms
// Reference grid: Sentinel-2 B11 native 20 m projection
// ============================================================

// 1. INPUT FARM ASSET
var farms = ee.FeatureCollection(
  'projects/ornate-crossbar-467105-i8/assets/telangana_balanced_140_farms'
);

// 2. SENTINEL-2 COLLECTION
var S2_COLLECTION = 'COPERNICUS/S2_SR_HARMONIZED';

var SPECTRAL_BANDS = [
  'B2', 'B3', 'B4', 'B5', 'B6',
  'B7', 'B8', 'B8A', 'B11', 'B12'
];

var OUTPUT_BANDS = [
  'B2', 'B3', 'B4', 'B5', 'B6',
  'B7', 'B8', 'B8A', 'B11', 'B12',
  'NDVI', 'EVI', 'NDWI', 'SAVI'
];

// 3. CLOUD AND SHADOW MASKING
function maskClouds(image) {
  var scl = image.select('SCL');

  // Preserve the original masking rules.
  var mask = scl.neq(0)
    .and(scl.neq(1))
    .and(scl.neq(3))
    .and(scl.neq(8))
    .and(scl.neq(9))
    .and(scl.neq(10))
    .and(scl.neq(11));

  // Convert Sentinel-2 reflectance to 0–1.
  var spectral = image.select(SPECTRAL_BANDS)
    .multiply(0.0001)
    .updateMask(mask);

  // 4. VEGETATION AND WATER INDICES
  var ndvi = spectral.normalizedDifference(
    ['B8', 'B4']
  ).rename('NDVI');

  var evi = spectral.expression(
    '2.5 * ((NIR - RED) / ' +
    '(NIR + 6 * RED - 7.5 * BLUE + 1))',
    {
      NIR: spectral.select('B8'),
      RED: spectral.select('B4'),
      BLUE: spectral.select('B2')
    }
  ).rename('EVI');

  var ndwi = spectral.normalizedDifference(
    ['B3', 'B8']
  ).rename('NDWI');

  var savi = spectral.expression(
    '1.5 * ((NIR - RED) / (NIR + RED + 0.5))',
    {
      NIR: spectral.select('B8'),
      RED: spectral.select('B4')
    }
  ).rename('SAVI');

  var result = spectral
    .addBands(ndvi)
    .addBands(evi)
    .addBands(ndwi)
    .addBands(savi);

  return result.copyProperties(image, [
    'system:time_start',
    'CLOUDY_PIXEL_PERCENTAGE',
    'MGRS_TILE'
  ]).set(
    'acquisition_date',
    ee.Date(image.get('system:time_start')).format('YYYY-MM-dd')
  );
}

// 5. CREATE ONE MOSAIC PER ACQUISITION DATE
function createDailyCollection(collection) {

  var distinctDates = collection.distinct([
    'acquisition_date'
  ]);

  var joined = ee.ImageCollection(
    ee.Join.saveAll({
      matchesKey: 'same_day_images'
    }).apply({
      primary: distinctDates,
      secondary: collection,
      condition: ee.Filter.equals({
        leftField: 'acquisition_date',
        rightField: 'acquisition_date'
      })
    })
  );

  var dailyCollection = joined.map(function(dateImage) {

    var sameDayImages = ee.ImageCollection.fromImages(
      ee.List(dateImage.get('same_day_images'))
    );

    // Descending sort puts the least cloudy image last.
    // Earth Engine mosaic gives priority to later images.
    var mosaic = sameDayImages
      .sort('CLOUDY_PIXEL_PERCENTAGE', false)
      .mosaic();

    return mosaic.set({
      'system:time_start': dateImage.get('system:time_start'),
      'acquisition_date': dateImage.get('acquisition_date')
    });
  });

  return ee.ImageCollection(dailyCollection);
}

// 6. EXTRACT OBSERVATIONS FOR ONE FARM
function extractFarmObservations(farm) {

  var geometry = farm.geometry();

  var startDate = ee.Date.parse(
    'YYYY-MM-dd',
    ee.String(farm.get('SDate'))
  );

  var endDate = ee.Date.parse(
    'YYYY-MM-dd',
    ee.String(farm.get('HDate'))
  );

  var collection = ee.ImageCollection(S2_COLLECTION)
    .filterBounds(geometry)
    .filterDate(startDate, endDate.advance(1, 'day'))
    .map(maskClouds);

  var dailyCollection = createDailyCollection(collection);

  var observations = dailyCollection.map(function(image) {

    // Use B11 as the common native 20 m reference grid.
    var referenceProjection = image.select('B11').projection();

    // Aggregate all 14 features on the same 20 m grid.
    var statistics = image.select(OUTPUT_BANDS).reduceRegion({
      reducer: ee.Reducer.mean(),
      geometry: geometry,
      crs: referenceProjection,
      scale: 20,
      maxPixels: 1e8,
      tileScale: 4
    });

    // Count valid B11 pixels on the same reference grid.
    var pixelCount = image.select('B11').reduceRegion({
      reducer: ee.Reducer.count(),
      geometry: geometry,
      crs: referenceProjection,
      scale: 20,
      maxPixels: 1e8,
      tileScale: 4
    });

    var validPixels = pixelCount.get('B11');

    var metadata = farm.toDictionary([
      'FarmID',
      'Crop',
      'District',
      'SDate',
      'HDate',
      'Season',
      'Area_Ha'
    ]);

    var properties = metadata
      .combine(statistics, true)
      .set('acquisition_date', image.get('acquisition_date'))
      .set('valid_pixels', validPixels);

    return ee.Feature(null, properties);
  });

  return ee.FeatureCollection(observations);
}

// 7. PROCESS ALL FARMS
var allObservations = ee.FeatureCollection(
  farms.iterate(function(farm, accumulated) {

    var farmObservations = extractFarmObservations(
      ee.Feature(farm)
    );

    return ee.FeatureCollection(accumulated)
      .merge(farmObservations);

  }, ee.FeatureCollection([]))
);

// 8. REMOVE OBSERVATIONS WITH NO VALID PIXELS
var cleanObservations = allObservations
  .filter(ee.Filter.notNull([
    'B8',
    'NDVI',
    'valid_pixels'
  ]))
  .filter(ee.Filter.gt('valid_pixels', 0));

// 9. BASIC OUTPUT CHECKS
print('Input farm sample:', farms.limit(3));

print(
  'Extracted observation sample:',
  cleanObservations.limit(5)
);

print(
  'Output feature names:',
  cleanObservations.first().propertyNames()
);

// 10. EXPORT CSV TO GOOGLE DRIVE
Export.table.toDrive({
  collection: cleanObservations,
  description: 'Telangana_Sentinel2_140_Farms_20m',
  folder: 'GEE_Exports',
  fileNamePrefix: 'Telangana_Sentinel2_140_Farms_20m',
  fileFormat: 'CSV'
});

var farms = ee.FeatureCollection(
  'projects/ornate-crossbar-467105-i8/assets/telangana_balanced_140_farms'
);

var testFarm = farms.filter(
  ee.Filter.eq('FarmID', 1329795)
).first();

var startDate = ee.Date('2024-01-01');
var endDate = ee.Date('2024-01-31');

var collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(testFarm.geometry())
  .filterDate(startDate, endDate)
  .sort('CLOUDY_PIXEL_PERCENTAGE');

print('Test farm:', testFarm);
print('Available Sentinel-2 images:', collection.size());

var image = ee.Image(collection.first());

var farmFeature = ee.Feature(testFarm);
var farmGeometry = farmFeature.geometry();

Map.centerObject(farmGeometry, 18);

Map.addLayer(
  ee.Image(image).select('B11'),
  {min: 0, max: 3000},
  'Sentinel-2 B11'
);

Map.addLayer(
  farmGeometry,
  {color: 'red'},
  'Farm boundary'
);

var pixelCount = image.select('B11').reduceRegion({
  reducer: ee.Reducer.count(),
  geometry: testFarm.geometry(),
  scale: 20,
  maxPixels: 1e8
});

print('Raw B11 pixel count:', pixelCount);
var scl = image.select('SCL');

var clearMask = scl.neq(0)
  .and(scl.neq(1))
  .and(scl.neq(3))
  .and(scl.neq(8))
  .and(scl.neq(9))
  .and(scl.neq(10))
  .and(scl.neq(11));

var maskedImage = image.updateMask(clearMask);

var maskedPixelCount = maskedImage.select('B11').reduceRegion({
  reducer: ee.Reducer.count(),
  geometry: farmGeometry,
  scale: 20,
  maxPixels: 1e8
});

print('Cloud-masked B11 pixel count:', maskedPixelCount);

var farmGeometry = ee.Feature(testFarm).geometry();

var januaryImages = ee.ImageCollection(
  'COPERNICUS/S2_SR_HARMONIZED'
)
.filterBounds(farmGeometry)
.filterDate('2024-01-01', '2024-02-01')
.sort('system:time_start');


var imageList = januaryImages.toList(januaryImages.size());

var pixelResults = ee.FeatureCollection(
  imageList.map(function(item) {

    var img = ee.Image(item);

    var rawCount = img.select('B11').reduceRegion({
      reducer: ee.Reducer.count(),
      geometry: farmGeometry,
      scale: 20,
      maxPixels: 1e8
    }).get('B11');

    var scl = img.select('SCL');

    var clearMask = scl.neq(0)
      .and(scl.neq(1))
      .and(scl.neq(3))
      .and(scl.neq(8))
      .and(scl.neq(9))
      .and(scl.neq(10))
      .and(scl.neq(11));

    var maskedCount = img.select('B11')
      .updateMask(clearMask)
      .reduceRegion({
        reducer: ee.Reducer.count(),
        geometry: farmGeometry,
        scale: 20,
        maxPixels: 1e8
      }).get('B11');

    return ee.Feature(null, {
      date: img.date().format('YYYY-MM-dd'),
      image_id: img.id(),
      raw_pixels: rawCount,
      cloud_masked_pixels: maskedCount
    });
  })
);

print('January pixel comparison:', pixelResults);
print('First observation:', pixelResults.first());
print('Raw pixel counts:', pixelResults.aggregate_array('raw_pixels'));
print('Cloud-masked pixel counts:', pixelResults.aggregate_array('cloud_masked_pixels'));
print(
  'Raw pixel counts:',
  pixelResults.aggregate_array('raw_pixels')
);

print(
  'Cloud-masked pixel counts:',
  pixelResults.aggregate_array('cloud_masked_pixels')
);

print(
  'Image dates:',
  pixelResults.aggregate_array('date')
);

var dailyMosaic = ee.ImageCollection(
  'COPERNICUS/S2_SR_HARMONIZED'
)
.filterBounds(farmGeometry)
.filterDate('2024-01-01', '2024-02-01')
.map(function(img) {
  var scl = img.select('SCL');

  var mask = scl.neq(0)
    .and(scl.neq(1))
    .and(scl.neq(3))
    .and(scl.neq(8))
    .and(scl.neq(9))
    .and(scl.neq(10))
    .and(scl.neq(11));

  return img.updateMask(mask)
    .copyProperties(img, ['system:time_start']);
})
.map(function(img) {
  return img.set(
    'date',
    img.date().format('YYYY-MM-dd')
  );
})
.distinct('date');

var dailyDates = dailyMosaic.aggregate_array('date');

var mosaicResults = ee.FeatureCollection(
  dailyDates.map(function(date) {
    date = ee.String(date);

    var sameDay = ee.ImageCollection(
      'COPERNICUS/S2_SR_HARMONIZED'
    )
    .filterBounds(farmGeometry)
    .filterDate(
      ee.Date(date),
      ee.Date(date).advance(1, 'day')
    )
    .map(function(img) {
      var scl = img.select('SCL');
      var mask = scl.neq(0)
        .and(scl.neq(1))
        .and(scl.neq(3))
        .and(scl.neq(8))
        .and(scl.neq(9))
        .and(scl.neq(10))
        .and(scl.neq(11));

      return img.updateMask(mask);
    });

    var mosaic = sameDay.mosaic();

    var count = mosaic.select('B11').reduceRegion({
      reducer: ee.Reducer.count(),
      geometry: farmGeometry,
      scale: 20,
      maxPixels: 1e8
    }).get('B11');

    return ee.Feature(null, {
      date: date,
      tile_count: sameDay.size(),
      mosaic_valid_pixels: count
    });
  })
);

print('Daily mosaic results:', mosaicResults);
print('Mosaic dates:', mosaicResults.aggregate_array('date'));
print('Tiles per date:', mosaicResults.aggregate_array('tile_count'));
print('Mosaic valid pixels:', mosaicResults.aggregate_array('mosaic_valid_pixels'));

var testImages = ee.ImageCollection(
  'COPERNICUS/S2_SR_HARMONIZED'
)
.filterBounds(farmGeometry)
.filterDate('2024-01-03', '2024-01-04')
.map(function(img) {
  var scl = img.select('SCL');

  var mask = scl.neq(0)
    .and(scl.neq(1))
    .and(scl.neq(3))
    .and(scl.neq(8))
    .and(scl.neq(9))
    .and(scl.neq(10))
    .and(scl.neq(11));

  return img.updateMask(mask);
});

print('B11 projections:', testImages.aggregate_array('system:id'));

var firstImage = ee.Image(testImages.first());
var referenceProjection = firstImage.select('B11').projection();

print('Reference projection:', referenceProjection);

var alignedImages = testImages.map(function(img) {
  return img.select('B11').reproject({
    crs: referenceProjection
  });
});

var alignedMosaic = alignedImages.mosaic();

var alignedCount = alignedMosaic.reduceRegion({
  reducer: ee.Reducer.count(),
  geometry: farmGeometry,
  crs: referenceProjection,
  scale: 20,
  maxPixels: 1e8
});

print('Aligned mosaic pixel count:', alignedCount);
// Test projection alignment across all six January dates

var januaryCollection = ee.ImageCollection(
  'COPERNICUS/S2_SR_HARMONIZED'
)
.filterBounds(farmGeometry)
.filterDate('2024-01-01', '2024-02-01');

var dates = ee.List(
  januaryCollection.aggregate_array('system:time_start')
).map(function(time) {
  return ee.Date(time).format('YYYY-MM-dd');
}).distinct().sort();

var alignmentResults = ee.FeatureCollection(
  dates.map(function(date) {

    date = ee.String(date);

    var sameDay = januaryCollection.filterDate(
      ee.Date(date),
      ee.Date(date).advance(1, 'day')
    );

    // Apply cloud mask to each tile
    var maskedImages = sameDay.map(function(img) {
      var scl = img.select('SCL');

      var mask = scl.neq(0)
        .and(scl.neq(1))
        .and(scl.neq(3))
        .and(scl.neq(8))
        .and(scl.neq(9))
        .and(scl.neq(10))
        .and(scl.neq(11));

      return img.updateMask(mask);
    });

    // Original mosaic
    var originalMosaic = maskedImages.mosaic();

    var originalCount = originalMosaic.select('B11')
      .reduceRegion({
        reducer: ee.Reducer.count(),
        geometry: farmGeometry,
        scale: 20,
        maxPixels: 1e8
      }).get('B11');

    // Use the first tile's B11 projection as reference
    var firstImage = ee.Image(maskedImages.first());
    var referenceProjection = firstImage.select('B11').projection();

    // Align every tile to the same grid
    var alignedImages = maskedImages.map(function(img) {
      return img.select('B11').reproject({
        crs: referenceProjection
      });
    });

    var alignedMosaic = alignedImages.mosaic();

    var alignedCount = alignedMosaic.reduceRegion({
      reducer: ee.Reducer.count(),
      geometry: farmGeometry,
      crs: referenceProjection,
      scale: 20,
      maxPixels: 1e8
    }).get('B11');

    return ee.Feature(null, {
      date: date,
      tile_count: sameDay.size(),
      original_pixels: originalCount,
      aligned_pixels: alignedCount
    });
  })
);

print('Six-date alignment comparison:', alignmentResults);
print('Dates:', alignmentResults.aggregate_array('date'));
print('Original mosaic counts:', alignmentResults.aggregate_array('original_pixels'));
print('Aligned mosaic counts:', alignmentResults.aggregate_array('aligned_pixels'));

// FAIR COMPARISON: Same CRS and scale for both mosaics

var comparisonDates = [
  '2024-01-03',
  '2024-01-08',
  '2024-01-13',
  '2024-01-18',
  '2024-01-23',
  '2024-01-28'
];

var correctedResults = ee.FeatureCollection(
  comparisonDates.map(function(date) {

    var dayStart = ee.Date(date);

    var sameDay = ee.ImageCollection(
      'COPERNICUS/S2_SR_HARMONIZED'
    )
    .filterBounds(farmGeometry)
    .filterDate(dayStart, dayStart.advance(1, 'day'))
    .map(maskClouds);

    var firstImage = ee.Image(sameDay.first());
    var referenceProjection =
      firstImage.select('B11').projection();

    // Original mosaic
    var original = sameDay.mosaic();

    // Projection-aligned mosaic
    var aligned = sameDay.map(function(img) {
      return img.select(OUTPUT_BANDS).reproject({
        crs: referenceProjection
      });
    }).mosaic();

    // Count original using the reference projection
    var originalCount = original.select('B11')
      .reduceRegion({
        reducer: ee.Reducer.count(),
        geometry: farmGeometry,
        crs: referenceProjection,
        scale: 20,
        maxPixels: 1e8
      }).get('B11');

    // Count aligned using exactly the same projection
    var alignedCount = aligned.select('B11')
      .reduceRegion({
        reducer: ee.Reducer.count(),
        geometry: farmGeometry,
        crs: referenceProjection,
        scale: 20,
        maxPixels: 1e8
      }).get('B11');

    return ee.Feature(null, {
      date: date,
      original_pixels: originalCount,
      aligned_pixels: alignedCount
    });
  })
);

print('Corrected comparison:', correctedResults);

print(
  'Original counts:',
  correctedResults.aggregate_array('original_pixels')
);

print(
  'Aligned counts:',
  correctedResults.aggregate_array('aligned_pixels')
);

var missingFarmIDs = [1304597, 1298212, 1331719];

var missingFarms = farms.filter(
  ee.Filter.inList('FarmID', missingFarmIDs)
);

var missingFarmResults = missingFarms.map(function(farm) {

  var geometry = farm.geometry();

  var start = ee.Date.parse(
    'YYYY-MM-dd',
    ee.String(farm.get('SDate'))
  );

  var end = ee.Date.parse(
    'YYYY-MM-dd',
    ee.String(farm.get('HDate'))
  );

  var rawCollection = ee.ImageCollection(S2_COLLECTION)
    .filterBounds(geometry)
    .filterDate(start, end.advance(1, 'day'));

  var maskedCollection = rawCollection.map(maskClouds);

  var pixelCounts = maskedCollection.map(function(image) {
    var count = image.select('B11').reduceRegion({
      reducer: ee.Reducer.count(),
      geometry: geometry,
      scale: 20,
      maxPixels: 1e8
    }).get('B11');

    return image.set('farm_pixel_count', count);
  });

  var usableImages = pixelCounts.filter(
    ee.Filter.gt('farm_pixel_count', 0)
  );

  return farm.set({
    'raw_image_count': rawCollection.size(),
    'masked_image_count': maskedCollection.size(),
    'usable_image_count': usableImages.size(),
    'maximum_valid_pixels': pixelCounts.aggregate_max(
      'farm_pixel_count'
    )
  });
});

print('Missing farm investigation:', missingFarmResults);
print(
  'Farm IDs:',
  missingFarmResults.aggregate_array('FarmID')
);

print(
  'Raw image counts:',
  missingFarmResults.aggregate_array('raw_image_count')
);

print(
  'Masked image counts:',
  missingFarmResults.aggregate_array('masked_image_count')
);

print(
  'Usable image counts:',
  missingFarmResults.aggregate_array('usable_image_count')
);

print(
  'Maximum valid pixels:',
  missingFarmResults.aggregate_array('maximum_valid_pixels')
);

var coverageResults = missingFarms.map(function(farm) {

  var geometry = farm.geometry();

  var start = ee.Date.parse(
    'YYYY-MM-dd',
    ee.String(farm.get('SDate'))
  );

  var end = ee.Date.parse(
    'YYYY-MM-dd',
    ee.String(farm.get('HDate'))
  );

  var collection = ee.ImageCollection(S2_COLLECTION)
    .filterBounds(geometry)
    .filterDate(start, end.advance(1, 'day'));

  var results = ee.FeatureCollection(collection.map(function(image) {

    var projection = image.select('B11').projection();

    var rawCount = image.select('B11').reduceRegion({
      reducer: ee.Reducer.count(),
      geometry: geometry,
      crs: projection,
      scale: 20,
      maxPixels: 1e8
    }).get('B11');

    var masked = ee.Image(maskClouds(ee.Image(image)));

    var maskedCount = masked.select('B11').reduceRegion({
      reducer: ee.Reducer.count(),
      geometry: geometry,
      crs: projection,
      scale: 20,
      maxPixels: 1e8
    }).get('B11');

    return ee.Feature(null, {
      FarmID: farm.get('FarmID'),
      date: image.date().format('YYYY-MM-dd'),
      raw_pixels: rawCount,
      masked_pixels: maskedCount
    });
  }));

  return results;
}).flatten();

print('Raw versus masked pixel results:', coverageResults);

print('Farm IDs:', coverageResults.aggregate_array('FarmID'));
print('Raw pixel counts:', coverageResults.aggregate_array('raw_pixels'));
print('Masked pixel counts:', coverageResults.aggregate_array('masked_pixels'));

var sclResults = ee.FeatureCollection(
  missingFarms.map(function(farm) {

    var geometry = farm.geometry();

    var start = ee.Date.parse(
      'YYYY-MM-dd',
      ee.String(farm.get('SDate'))
    );

    var end = ee.Date.parse(
      'YYYY-MM-dd',
      ee.String(farm.get('HDate'))
    );

    var collection = ee.ImageCollection(S2_COLLECTION)
      .filterBounds(geometry)
      .filterDate(start, end.advance(1, 'day'));

    return collection.map(function(image) {

      var scl = image.select('SCL');

      var histogram = scl.reduceRegion({
        reducer: ee.Reducer.frequencyHistogram(),
        geometry: geometry,
        crs: scl.projection(),
        scale: 20,
        maxPixels: 1e8
      }).get('SCL');

      return ee.Feature(null, {
        FarmID: farm.get('FarmID'),
        date: image.date().format('YYYY-MM-dd'),
        SCL_classes: histogram
      });
    });
  }).flatten()
);

print('SCL classification results:', sclResults);


